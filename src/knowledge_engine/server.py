"""FastAPI 服务：检索 / 问答（含流式）/ 统计 / 内置搜索页 / 管理端点。

路由一览：
  GET  /                 → 重定向到 /ui
  GET  /ui               → 内置搜索页（单文件 HTML，无构建步骤）
  GET  /health           → 存活探针
  GET  /stats            → 四库规模 / 模型 / 缓存 / 上次构建
  GET  /stats/trending   → 近 N 天热点问题（查询日志）
  POST /search           → 混合检索（LRU 缓存）
  GET  /search           → 同上，GET 便于浏览器直调
  POST /ask              → 引用回答（无 LLM 配置时退化为证据列表）
  POST /ask/stream       → SSE 流式问答：evidence → delta* → done
  POST /admin/reload     → 热加载 BM25
  POST /admin/rebuild    → 触发构建（并清缓存）
"""
from __future__ import annotations

import json
import logging
import time
from collections import deque
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import Depends, FastAPI, Header, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, RedirectResponse, StreamingResponse
from pydantic import BaseModel, Field

from .analytics import QueryCache, QueryLog, SemanticCache
from .config import load_settings
from .engine import Engine
from .schemas import SOURCE_LABELS

log = logging.getLogger(__name__)

STATIC_DIR = Path(__file__).parent / "static"
SESSION_TURNS = 3  # 多轮对话保留的最近轮数


class SearchRequest(BaseModel):
    query: str = Field(min_length=1, max_length=500)
    k: int = Field(default=8, ge=1, le=50)
    source: str | None = Field(default=None, description="doubao/obsidian/resources/internship")
    category: str | None = Field(default=None, description="按一级分类过滤")
    mode: str = Field(default="hybrid", description="hybrid | bm25 | vector")
    group_by_doc: bool = Field(default=False, description="按文档去重（一篇只留最相关块）")


class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=1000)
    k: int = Field(default=8, ge=1, le=20)
    source: str | None = None
    category: str | None = None
    session_id: str | None = Field(default=None, max_length=100,
                                   description="多轮会话 ID；带上后支持追问与指代消解")


def create_app(engine: Engine | None = None) -> FastAPI:
    settings_for_net = engine.s if engine is not None else load_settings()

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        if state["engine"] is None:
            log.info("FastAPI 启动，索引将在首次请求时惰性加载")
        yield

    app = FastAPI(title="Knowledge Engine", version="1.2.0",
                  description="四库统一混合检索问答引擎（BM25 + 向量 + 重排 + 引用）",
                  lifespan=lifespan)
    # CORS 白名单：索引含私人笔记，绝不允许任意来源
    app.add_middleware(
        CORSMiddleware, allow_origins=list(settings_for_net.cors_origins or []),
        allow_methods=["GET", "POST"], allow_headers=["*"],
    )
    state: dict = {"engine": engine, "cache": QueryCache(), "qlog": None, "scache": None,
                   "sessions": {}}

    def _check_token(x_token: str | None, expected: str, header: str):
        if expected and x_token != expected:
            raise HTTPException(401, f"缺少或错误的 {header}")

    def require_admin(x_admin_token: str | None = Header(default=None)):
        """/admin/* 防护：配置 KE_ADMIN_TOKEN 后校验；非回环绑定且未配置令牌时进程无法启动。"""
        _check_token(x_admin_token, get_engine().s.admin_token, "X-Admin-Token")

    def require_read(x_read_token: str | None = Header(default=None)):
        """读接口防护：索引含私人笔记时设置 KE_READ_TOKEN 启用。"""
        _check_token(x_read_token, get_engine().s.read_token, "X-Read-Token")

    def get_engine() -> Engine:
        if state["engine"] is None:
            state["engine"] = Engine()  # 首次请求惰性加载
        if state["scache"] is None:  # 测试注入的引擎也要能拿到语义缓存
            state["scache"] = SemanticCache(state["engine"].s.semantic_threshold)
        return state["engine"]

    def get_qlog() -> QueryLog:
        if state["qlog"] is None:
            state["qlog"] = QueryLog(get_engine().s.db_path)
        return state["qlog"]

    def _log_query(endpoint: str, text: str, req, body: dict, cached: bool, latency_ms: float):
        try:
            results = (body.get("results") or body.get("evidence")
                       or body.get("citations") or [])
            get_qlog().log(
                query=text, endpoint=endpoint, mode=req.mode if hasattr(req, "mode") else "",
                k=req.k, source=req.source, category=getattr(req, "category", None),
                latency_ms=latency_ms, n_hits=body.get("total", len(results)),
                top_doc_id=(results[0].get("doc_id", "") if results else ""),
                cache_hit=int(cached),
            )
        except Exception as e:  # 日志失败不影响检索
            log.debug("query log failed: %s", e)

    @app.get("/")
    def index():
        return RedirectResponse("/ui")

    @app.get("/ui", response_class=HTMLResponse)
    def ui():
        return (STATIC_DIR / "index.html").read_text(encoding="utf-8")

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
    def related(doc_id: str = Query(min_length=1), k: int = Query(default=5, ge=1, le=20)):
        """相关笔记推荐（khoj / Obsidian Smart Connections 思路）：
        用该文档首块向量做近邻检索，按文档去重排除自身。"""
        e = get_engine()
        seed = e.store.seed_text(doc_id)
        if not seed:
            raise HTTPException(404, f"doc 不存在: {doc_id}")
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
        version = e.store.get_meta("last_build")  # 重建索引后缓存自然失效
        prefix = (req.k, req.source, req.category, req.mode, version)
        key = (req.query.strip().lower(),) + prefix

        cached = state["cache"].get(key)
        if cached is not None:
            body = {**cached, "cached": True}
            _log_query("/search", req.query, req, body, cached=True, latency_ms=body["latency_ms"])
            return body

        # 语义缓存（GPTCache 思路）：精确未命中时，相似 query 直接返回；
        # 向量在此只算一次，检索路复用（省一次 embed_query）
        qvec = None
        if e.s.semantic_cache:
            qvec = e.embedder.embed_query(req.query)
            sem = state["scache"].lookup(prefix, qvec)
            if sem is not None:
                _q, sem_body, sim = sem
                body = {**sem_body, "cached": f"semantic:{sim:.3f}"}
                _log_query("/search", req.query, req, body, cached=True,
                           latency_ms=body["latency_ms"])
                return body

        t0 = time.perf_counter()
        trace: dict = {}
        hits = e.search(req.query, k=req.k, source=req.source, category=req.category,
                        mode=req.mode, query_vector=qvec, trace_out=trace)
        if req.group_by_doc:
            seen: set[str] = set()
            deduped = []
            for h in hits:
                if h.doc_id in seen:
                    continue
                seen.add(h.doc_id)
                deduped.append(h)
            hits = deduped
        body = {
            "query": req.query, "mode": req.mode, "total": len(hits), "cached": False,
            "latency_ms": round((time.perf_counter() - t0) * 1000, 1),
            "results": [h.__dict__ for h in hits],
            "trace": trace,
        }
        # 本库直答卡（摘录式）：在 top-3 命中里选"与查询词重叠度最高"的摘录，
        # 而非固定 hits[0]——最相关块的下一段未必是最相关内容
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
                overlap = len({t for t in qtokens if t in text})
                if overlap > best_overlap:
                    best_overlap, best_digest = overlap, text
                    best_meta = cand
            if best_digest:
                body["digest"] = {
                    "text": best_digest, "doc_id": best_meta.doc_id,
                    "title": best_meta.doc_title, "source": best_meta.source,
                    "url": best_meta.url or best_meta.path, "weight": best_meta.weight,
                }
        state["cache"].put(key, body)
        if e.s.semantic_cache:
            state["scache"].put(prefix, req.query, qvec or e.embedder.embed_query(req.query), body)
        _log_query("/search", req.query, req, body, cached=False, latency_ms=body["latency_ms"])
        return body

    @app.post("/search", dependencies=[Depends(require_read)])
    def search(req: SearchRequest):
        return _search_impl(req)

    @app.get("/search", dependencies=[Depends(require_read)])
    def search_get(q: str = Query(min_length=1), k: int = 8, source: str | None = None,
                   category: str | None = None, mode: str = "hybrid"):
        return _search_impl(SearchRequest(query=q, k=k, source=source, category=category, mode=mode))

    def _prepare_ask(req: AskRequest) -> tuple[Engine, str, list]:
        """解析多轮上下文：返回 (engine, 用于检索的问题, 历史)。

        有历史且配置了 LLM 时，先做指代消解改写（"它怎么办？"→ 独立问题）；
        改写失败/未配置时退回原问题，多轮自动降级为单轮。
        """
        e = get_engine()
        history: list = []
        if req.session_id:
            history = list(state["sessions"].get(req.session_id, []))
        search_q = req.question
        if history and e.s.qa_model and e.s.openai_base_url:
            from .qa import rewrite_standalone

            search_q = rewrite_standalone(req.question, history, e.s.openai_base_url,
                                          e.s.openai_api_key, e.s.qa_model)
        return e, search_q, history

    def _remember(req: AskRequest, question: str, answer: str):
        if req.session_id:
            dq = state["sessions"].setdefault(req.session_id, deque(maxlen=SESSION_TURNS))
            dq.append((question, answer[:500]))

    @app.post("/ask", dependencies=[Depends(require_read)])
    def ask(req: AskRequest):
        e, search_q, history = _prepare_ask(req)
        t0 = time.perf_counter()
        result = e.ask(search_q, k=req.k, source=req.source, category=req.category,
                       history=history)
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

        def sse(event: str, data) -> str:
            return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"

        def gen():
            t0 = time.perf_counter()
            hits = e.search(search_q, k=req.k, source=req.source, category=req.category)
            _log_query("/ask/stream", search_q, req,
                       {"total": len(hits),
                        "results": [{"doc_id": h.doc_id} for h in hits[:1]]},
                       cached=False, latency_ms=round((time.perf_counter() - t0) * 1000, 1))
            if not hits:
                yield sse("done", {"mode": "no-evidence",
                                   "answer": "资料库中没有检索到与问题相关的内容。", "citations": []})
                return
            if not s.qa_model or not s.openai_base_url:
                # 未配 LLM：流式吐证据列表，诚实标注模式
                yield sse("evidence", [
                    {"n": i, "doc_id": h.doc_id, "title": h.doc_title, "source": h.source,
                     "url": h.url, "path": h.path, "snippet": h.snippet, "score": h.score}
                    for i, h in enumerate(hits, 1)
                ])
                yield sse("done", {"mode": "retrieval-only",
                                   "latency_ms": round((time.perf_counter() - t0) * 1000, 1)})
                return
            from .qa import stream_ask_events

            final = {"answer": ""}
            for ev in stream_ask_events(search_q, hits, s.openai_base_url,
                                        s.openai_api_key, s.qa_model,
                                        s.qa_max_context_chars, s.qa_temperature,
                                        history=history, compress=s.qa_sentence_compress):
                if ev["event"] == "done":
                    final["answer"] = ev["data"].get("answer", "")
                yield sse(ev["event"], ev["data"])
            _remember(req, req.question, final["answer"])

        return StreamingResponse(gen(), media_type="text/event-stream",
                                 headers={"Cache-Control": "no-cache",
                                          "X-Accel-Buffering": "no"})

    @app.post("/admin/reload", dependencies=[Depends(require_admin)])
    def admin_reload():
        get_engine().reload()
        state["cache"].clear()
        if state["scache"]:
            state["scache"].clear()
        return {"ok": True, "msg": "BM25 已从 store 重建，缓存已清空"}

    @app.post("/admin/rebuild", dependencies=[Depends(require_admin)])
    def admin_rebuild(full: bool = False):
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
    uvicorn.run(app, host=s.host, port=s.port)
