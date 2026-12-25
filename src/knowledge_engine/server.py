"""FastAPI 服务：检索 / 问答（含流式）/ 相关推荐 / 统计 / 内置搜索页 / 管理端点。

路由一览：
  GET  /                 → 重定向到 /ui
  GET  /ui               → 内置搜索页（单文件 HTML，无构建步骤）
  GET  /health           → 存活探针
  GET  /stats            → 四库规模 / 模型 / 缓存 / 上次构建
  GET  /stats/trending   → 近 N 天热点问题（查询日志）
  GET  /related          → 语义相近文档推荐
  POST /search           → 混合检索（精确 + 语义 LRU 缓存）
  GET  /search           → 同上，GET 便于浏览器直调
  POST /ask              → 引用回答（无 LLM 配置时退化为证据列表）
  POST /ask/stream       → SSE 流式问答：evidence → delta* → done
  POST /admin/reload     → 热加载 BM25 并清空缓存
  POST /admin/rebuild    → 触发索引构建并清空缓存
"""
from __future__ import annotations

import hmac
import json
import logging
import threading
import time
from collections import OrderedDict, deque
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import Depends, FastAPI, Header, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, JSONResponse, RedirectResponse, StreamingResponse
from pydantic import BaseModel, Field

from .analytics import QueryCache, QueryLog, SemanticCache
from .config import Settings, load_settings
from .engine import Engine, dedupe_hits_by_doc
from .schemas import SOURCE_LABELS

log = logging.getLogger(__name__)

STATIC_DIR = Path(__file__).parent / "static"
SESSION_TURNS = 3       # 多轮对话保留的最近轮数
MAX_SESSIONS = 256      # 进程内多轮会话 LRU 上限，防任意 session_id 撑爆内存
_LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})


def validate_bind_security(host: str, settings: Settings) -> None:
    """统一启动安全基线：CLI 与 server.__main__ 共用，杜绝绕过。"""
    bind = (host or "").strip()
    if bind not in _LOOPBACK_HOSTS:
        if not settings.admin_token:
            raise SystemExit(
                f"拒绝启动：绑定 {bind} 会向局域网暴露含私人笔记的索引。\n"
                f"请设置 KE_ADMIN_TOKEN（管理端点）并建议同时设置 KE_READ_TOKEN（读接口）后重试，"
                f"或保持 127.0.0.1 本机使用。"
            )
        if not settings.read_token:
            log.warning(
                "安全提醒：服务绑定于非回环地址 %s 但未配置 KE_READ_TOKEN，"
                "局域网内任意客户端可访问 /search 与 /ask，建议尽快配置 KE_READ_TOKEN。",
                bind,
            )


def _constant_time_eq(provided: str | None, expected: str) -> bool:
    if provided is None:
        return False
    return hmac.compare_digest(provided.encode("utf-8"), expected.encode("utf-8"))


class SearchRequest(BaseModel):
    query: str = Field(min_length=1, max_length=500)
    k: int = Field(default=8, ge=1, le=50)
    source: str | None = Field(default=None, max_length=64,
                               description="doubao/obsidian/resources/internship")
    category: str | None = Field(default=None, max_length=128, description="按一级分类过滤")
    mode: str = Field(default="hybrid", description="hybrid | bm25 | vector")
    group_by_doc: bool = Field(default=False, description="按文档去重（一篇只留最相关块）")


class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=1000)
    k: int = Field(default=8, ge=1, le=20)
    source: str | None = Field(default=None, max_length=64)
    category: str | None = Field(default=None, max_length=128)
    session_id: str | None = Field(default=None, max_length=100,
                                   description="多轮会话 ID；带上后支持追问与指代消解")


def create_app(engine: Engine | None = None) -> FastAPI:
    settings_for_net = engine.s if engine is not None else load_settings()
    owns_engine = engine is None

    init_lock = threading.Lock()
    admin_lock = threading.Lock()
    sessions_lock = threading.Lock()
    ui_cache: dict[str, object] = {"mtime_ns": -1, "html": ""}

    state: dict = {
        "engine": engine,
        "cache": QueryCache(),
        "qlog": None,
        "scache": None,
        "sessions": OrderedDict(),  # session_id -> deque[(q, a)]
    }

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        if state["engine"] is None:
            log.info("FastAPI 启动，索引将在首次请求时惰性加载")
        try:
            yield
        finally:
            if owns_engine and state["engine"] is not None:
                state["engine"].close()

    app = FastAPI(
        title="Knowledge Engine",
        version="1.2.0",
        description="四库统一混合检索问答引擎（BM25 + 向量 + 重排 + 引用）",
        lifespan=lifespan,
    )
    # CORS 白名单：索引含私人笔记，绝不使用通配来源或通配请求头
    app.add_middleware(
        CORSMiddleware,
        allow_origins=list(settings_for_net.cors_origins or []),
        allow_methods=["GET", "POST"],
        allow_headers=["Content-Type", "X-Read-Token", "X-Admin-Token"],
    )

    @app.exception_handler(Exception)
    async def _unhandled_exception_handler(_request: Request, exc: Exception):
        log.exception("未捕获的服务端异常: %s", exc)
        return JSONResponse(status_code=500, content={"detail": "内部服务错误"})

    def get_engine() -> Engine:
        if state["engine"] is not None and state["scache"] is not None:
            return state["engine"]
        with init_lock:
            if state["engine"] is None:
                state["engine"] = Engine()  # 首次请求惰性加载
            if state["scache"] is None:
                state["scache"] = SemanticCache(state["engine"].s.semantic_threshold)
            return state["engine"]

    def get_qlog() -> QueryLog:
        if state["qlog"] is not None:
            return state["qlog"]
        db_path = get_engine().s.db_path
        with init_lock:
            if state["qlog"] is None:
                state["qlog"] = QueryLog(db_path)
            return state["qlog"]

    def _check_token(x_token: str | None, expected: str, header: str) -> None:
        if expected and not _constant_time_eq(x_token, expected):
            raise HTTPException(401, f"缺少或错误的 {header}")

    def require_admin(x_admin_token: str | None = Header(default=None)) -> None:
        """/admin/* 防护：配置 KE_ADMIN_TOKEN 后常量时间校验。"""
        _check_token(x_admin_token, get_engine().s.admin_token, "X-Admin-Token")

    def require_read(x_read_token: str | None = Header(default=None)) -> None:
        """读接口防护：索引含私人笔记时设置 KE_READ_TOKEN 启用。"""
        _check_token(x_read_token, get_engine().s.read_token, "X-Read-Token")

    def _log_query(endpoint: str, text: str, req, body: dict, cached: bool, latency_ms: float) -> None:
        try:
            results = (
                body.get("results") or body.get("evidence") or body.get("citations") or []
            )
            get_qlog().log(
                query=text,
                endpoint=endpoint,
                mode=req.mode if hasattr(req, "mode") else "",
                k=req.k,
                source=req.source,
                category=getattr(req, "category", None),
                latency_ms=latency_ms,
                n_hits=body.get("total", len(results)),
                top_doc_id=(results[0].get("doc_id", "") if results else ""),
                cache_hit=int(cached),
            )
        except Exception as e:  # 日志失败不影响检索
            log.debug("query log failed: %s", e)

    def _load_ui_html() -> str:
        html_path = STATIC_DIR / "index.html"
        mtime_ns = html_path.stat().st_mtime_ns
        if ui_cache["mtime_ns"] != mtime_ns:
            ui_cache["html"] = html_path.read_text(encoding="utf-8")
            ui_cache["mtime_ns"] = mtime_ns
        return str(ui_cache["html"])

    @app.get("/")
    def index():
        return RedirectResponse("/ui")

    @app.get("/ui", response_class=HTMLResponse)
    def ui():
        return _load_ui_html()

    @app.get("/health")
    def health():
        return {"status": "ok", "time": time.strftime("%Y-%m-%d %H:%M:%S")}

    @app.get("/stats", dependencies=[Depends(require_read)])
    def stats():
        e = get_engine()
        st = e.store.stats()
        return {
            **st,
            "sources_zh": SOURCE_LABELS,
            "embed_model": e.s.embed_model,
            "reranker": type(e.reranker).__name__ if e.reranker else None,
            "last_build": e.store.get_meta("last_build"),
            "cache": state["cache"].stats(),
            "queries_logged": get_qlog().total(),
        }

    @app.get("/stats/trending", dependencies=[Depends(require_read)])
    def trending(days: int = Query(default=7, ge=1, le=90), limit: int = Query(default=10, ge=1, le=50)):
        return {"days": days, "items": get_qlog().trending(days, limit)}

    @app.get("/related", dependencies=[Depends(require_read)])
    def related(doc_id: str = Query(min_length=1, max_length=200),
                k: int = Query(default=5, ge=1, le=20)):
        """相关笔记推荐（khoj / Obsidian Smart Connections 思路）：
        用该文档代表块向量做近邻检索，按文档去重排除自身。"""
        e = get_engine()
        seed = e.store.seed_text(doc_id)
        if not seed:
            raise HTTPException(404, "文档不存在")
        qvec = e.embedder.embed_query(seed)
        pairs = e.chroma.query(qvec, k * 3 + 5)
        rows = e.store.chunk_by_ids([cid for cid, _ in pairs])
        out: list[dict] = []
        seen: set[str] = set()
        for cid, sim in sorted(pairs, key=lambda x: x[1], reverse=True):
            row = rows.get(cid)
            if row is None or row.doc_id == doc_id or row.doc_id in seen:
                continue
            seen.add(row.doc_id)
            out.append({
                "doc_id": row.doc_id, "title": row.doc_title, "source": row.source,
                "category": row.category, "url": row.url, "path": row.path,
                "sim": round(sim, 3),
            })
            if len(out) >= k:
                break
        return {"doc_id": doc_id, "related": out}

    def _search_impl(req: SearchRequest) -> dict:
        if req.mode not in ("hybrid", "bm25", "vector"):
            raise HTTPException(400, "mode 必须是 hybrid/bm25/vector")
        e = get_engine()
        norm_source = (req.source or "").strip() or None
        norm_category = (req.category or "").strip() or None
        version = e.store.get_meta("last_build")  # 重建索引后缓存自然失效
        # 缓存键包含 group_by_doc 与归一化过滤条件，彻底避免缓存串味/碎片化
        prefix = (req.k, norm_source, norm_category, req.mode, bool(req.group_by_doc), version)
        key = (req.query.strip().lower(),) + prefix

        cached = state["cache"].get(key)
        if cached is not None:
            cached["cached"] = True
            _log_query("/search", req.query, req, cached, cached=True, latency_ms=cached["latency_ms"])
            return cached

        # 语义缓存仅在涉及向量路时启用（bm25 模式不额外调用 embed_query）
        use_semantic = bool(e.s.semantic_cache and req.mode != "bm25")
        qvec = None
        if use_semantic:
            qvec = e.embedder.embed_query(req.query)
            sem = state["scache"].lookup(prefix, qvec)
            if sem is not None:
                _q, sem_body, sim = sem
                sem_body["cached"] = f"semantic:{sim:.3f}"
                _log_query("/search", req.query, req, sem_body, cached=True,
                           latency_ms=sem_body["latency_ms"])
                return sem_body

        t0 = time.perf_counter()
        trace: dict = {}
        hits = e.search(
            req.query, k=req.k, source=norm_source, category=norm_category,
            mode=req.mode, query_vector=qvec, trace_out=trace,
        )
        if req.group_by_doc:
            hits = dedupe_hits_by_doc(hits)
        body: dict = {
            "query": req.query,
            "mode": req.mode,
            "total": len(hits),
            "cached": False,
            "latency_ms": round((time.perf_counter() - t0) * 1000, 1),
            "results": [h.__dict__ for h in hits],
            "trace": trace,
        }
        # 本库直答卡（摘录式）：在 top-3 命中里选与查询词重叠度最高的摘录
        if hits:
            from .bm25 import tokenize as _tok
            from .qa import compress_sentences

            qtokens = [t for t in _tok(req.query) if len(t) > 1]
            best_digest, best_meta, best_overlap = None, None, -1
            for cand in hits[:3]:
                try:
                    text = compress_sentences(cand.parent or cand.text, qtokens, 220)
                except Exception:
                    text = (cand.parent or cand.text)[:220]
                overlap = len({t for t in qtokens if t in text.lower()})
                if overlap > best_overlap:
                    best_overlap, best_digest = overlap, text
                    best_meta = cand
            if best_digest and best_meta is not None:
                body["digest"] = {
                    "text": best_digest, "doc_id": best_meta.doc_id,
                    "title": best_meta.doc_title, "source": best_meta.source,
                    "url": best_meta.url or best_meta.path, "weight": best_meta.weight,
                }
        state["cache"].put(key, body)
        if use_semantic:
            vec_to_store = qvec if qvec is not None else e.embedder.embed_query(req.query)
            state["scache"].put(prefix, req.query, vec_to_store, body)
        _log_query("/search", req.query, req, body, cached=False, latency_ms=body["latency_ms"])
        return body

    @app.post("/search", dependencies=[Depends(require_read)])
    def search(req: SearchRequest):
        return _search_impl(req)

    @app.get("/search", dependencies=[Depends(require_read)])
    def search_get(
        q: str = Query(min_length=1, max_length=500),
        k: int = Query(default=8, ge=1, le=50),
        source: str | None = Query(default=None, max_length=64),
        category: str | None = Query(default=None, max_length=128),
        mode: str = Query(default="hybrid"),
        group_by_doc: bool = Query(default=False),
    ):
        return _search_impl(
            SearchRequest(
                query=q, k=k, source=source, category=category,
                mode=mode, group_by_doc=group_by_doc,
            )
        )

    def _prepare_ask(req: AskRequest) -> tuple[Engine, str, list]:
        """解析多轮上下文：返回 (engine, 用于检索的问题, 历史)。"""
        e = get_engine()
        history: list = []
        if req.session_id:
            with sessions_lock:
                dq = state["sessions"].get(req.session_id)
                if dq is not None:
                    state["sessions"].move_to_end(req.session_id)
                    history = list(dq)
        search_q = req.question
        if history and e.s.qa_model and e.s.openai_base_url:
            from .qa import rewrite_standalone

            search_q = rewrite_standalone(
                req.question, history, e.s.openai_base_url,
                e.s.openai_api_key, e.s.qa_model,
            )
        return e, search_q, history

    def _remember(req: AskRequest, question: str, answer: str) -> None:
        if not req.session_id:
            return
        with sessions_lock:
            sessions: OrderedDict = state["sessions"]
            dq = sessions.get(req.session_id)
            if dq is None:
                dq = deque(maxlen=SESSION_TURNS)
                sessions[req.session_id] = dq
            sessions.move_to_end(req.session_id)
            while len(sessions) > MAX_SESSIONS:
                sessions.popitem(last=False)
            dq.append((question, (answer or "")[:500]))

    @app.post("/ask", dependencies=[Depends(require_read)])
    def ask(req: AskRequest):
        e, search_q, history = _prepare_ask(req)
        norm_source = (req.source or "").strip() or None
        norm_category = (req.category or "").strip() or None
        t0 = time.perf_counter()
        result = e.ask(
            search_q, k=req.k, source=norm_source, category=norm_category, history=history
        )
        latency = round((time.perf_counter() - t0) * 1000, 1)
        result["latency_ms"] = latency
        if search_q != req.question:
            result["rewritten_from"] = req.question
            result["search_query"] = search_q
        _log_query("/ask", search_q, req, result, cached=False, latency_ms=latency)
        _remember(req, req.question, result.get("answer", ""))
        return result

    @app.post("/ask/stream", dependencies=[Depends(require_read)])
    def ask_stream(req: AskRequest):
        e, search_q, history = _prepare_ask(req)
        s = e.s
        norm_source = (req.source or "").strip() or None
        norm_category = (req.category or "").strip() or None

        def sse(event: str, data) -> str:
            return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"

        def gen():
            t0 = time.perf_counter()
            hits = dedupe_hits_by_doc(
                e.search(search_q, k=req.k, source=norm_source, category=norm_category)
            )
            _log_query(
                "/ask/stream", search_q, req,
                {"total": len(hits), "results": [{"doc_id": h.doc_id} for h in hits[:1]]},
                cached=False, latency_ms=round((time.perf_counter() - t0) * 1000, 1),
            )
            if not hits:
                yield sse("done", {
                    "mode": "no-evidence",
                    "answer": "资料库中没有检索到与问题相关的内容。",
                    "citations": [],
                    "citation_status": "none",
                })
                return
            if not s.qa_model or not s.openai_base_url:
                # 未配 LLM：流式吐证据列表，诚实标注模式
                yield sse("evidence", [
                    {"n": i, "doc_id": h.doc_id, "title": h.doc_title, "source": h.source,
                     "url": h.url, "path": h.path, "snippet": h.snippet, "score": h.score}
                    for i, h in enumerate(hits, 1)
                ])
                yield sse("done", {
                    "mode": "retrieval-only",
                    "latency_ms": round((time.perf_counter() - t0) * 1000, 1),
                })
                return
            from .qa import stream_ask_events

            final = {"answer": ""}
            try:
                for ev in stream_ask_events(
                    search_q, hits, s.openai_base_url, s.openai_api_key, s.qa_model,
                    s.qa_max_context_chars, s.qa_temperature,
                    history=history, compress=s.qa_sentence_compress,
                ):
                    if ev["event"] == "done":
                        final["answer"] = ev["data"].get("answer", "")
                    yield sse(ev["event"], ev["data"])
            except Exception as exc:
                log.exception("SSE /ask/stream 上游生成异常: %s", exc)
                yield sse("error", {"detail": "流式生成失败，请稍后重试"})
                return
            _remember(req, req.question, final["answer"])

        return StreamingResponse(
            gen(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    @app.post("/admin/reload", dependencies=[Depends(require_admin)])
    def admin_reload():
        with admin_lock:
            get_engine().reload()
            state["cache"].clear()
            if state["scache"]:
                state["scache"].clear()
        return {"ok": True, "msg": "BM25 已从 store 重建，缓存已清空"}

    @app.post("/admin/rebuild", dependencies=[Depends(require_admin)])
    def admin_rebuild(full: bool = False):
        with admin_lock:
            e = get_engine()
            summary = e.build(full=full)
            state["cache"].clear()
            if state["scache"]:
                state["scache"].clear()
        return {"ok": True, "summary": summary}

    return app


app = create_app()

if __name__ == "__main__":
    import uvicorn

    s = load_settings()
    validate_bind_security(s.host, s)
    uvicorn.run(app, host=s.host, port=s.port)
