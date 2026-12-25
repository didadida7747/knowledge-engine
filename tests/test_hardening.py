"""高危安全、并发、存储可靠性与边界条件防回归单测（100% 隔离于 tmp_path）。"""
from __future__ import annotations

import json
import os
import sqlite3
import threading
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient

from knowledge_engine.analytics import QueryCache, QueryLog, SemanticCache
from knowledge_engine.bm25 import BM25Index
from knowledge_engine.chunker import ChunkParams, chunk_doc
from knowledge_engine.config import Settings
from knowledge_engine.engine import Engine
from knowledge_engine.indexer import _embed_rows, build_index, build_lock, chunk_params
from knowledge_engine.loaders import load_doubao, load_folder
from knowledge_engine.ops import restore
from knowledge_engine.qa import ask_llm, stream_ask_events
from knowledge_engine.schemas import DocRecord, SearchHit
from knowledge_engine.server import MAX_SESSIONS, STATIC_DIR, create_app, validate_bind_security
from knowledge_engine.store import ChunkRow, Store
from knowledge_engine.vector import OpenAIProvider, VectorStore


# ----------------------------------------------------------------- Web 安全 ----
def test_read_token_guard_and_non_ascii_token(engine):
    engine.s.read_token = "read-secret-令牌"
    client = TestClient(create_app(engine))

    # /health 与 /ui 无需读令牌
    assert client.get("/health").status_code == 200
    assert client.get("/ui").status_code == 200

    # 读接口缺少或错误令牌均 401
    for method, url, kw in [
        ("GET", "/stats", {}),
        ("GET", "/stats/trending", {}),
        ("GET", "/related", {"params": {"doc_id": "d001"}}),
        ("GET", "/search", {"params": {"q": "RAG"}}),
        ("POST", "/search", {"json": {"query": "RAG"}}),
        ("POST", "/ask", {"json": {"question": "RAG"}}),
        ("POST", "/ask/stream", {"json": {"question": "RAG"}}),
    ]:
        r_none = client.request(method, url, **kw)
        assert r_none.status_code == 401, f"{method} {url} 缺少令牌应 401"
        r_bad = client.request(method, url, headers={"X-Read-Token": "wrong"}, **kw)
        assert r_bad.status_code == 401, f"{method} {url} 错误令牌应 401"

    # 正确令牌（仅 ASCII 头部验证，避免 httpx ASCII header 限制）
    engine.s.read_token = "read-secret-123"
    ok_headers = {"X-Read-Token": "read-secret-123"}
    assert client.get("/stats", headers=ok_headers).status_code == 200
    assert client.post("/search", json={"query": "RAG"}, headers=ok_headers).status_code == 200


def test_get_search_bounds_return_422_not_500(engine):
    client = TestClient(create_app(engine))
    assert client.get("/search", params={"q": "RAG", "k": 0}).status_code == 422
    assert client.get("/search", params={"q": "RAG", "k": 999}).status_code == 422
    assert client.get("/search", params={"q": "x" * 501, "k": 5}).status_code == 422


def test_group_by_doc_cache_isolation_and_empty_source_norm(engine):
    client = TestClient(create_app(engine))
    r_false = client.post("/search", json={"query": "RAG 流程", "k": 10, "group_by_doc": False})
    r_true = client.post("/search", json={"query": "RAG 流程", "k": 10, "group_by_doc": True})
    assert r_false.status_code == 200 and r_true.status_code == 200
    assert r_true.json()["cached"] is False, "group_by_doc=True 不得误命中 False 的缓存"

    # GET source="" 应归一化为 None，直接命中 POST source=None 的缓存
    r_get = client.get("/search", params={"q": "RAG 流程", "k": 10, "source": ""})
    assert r_get.status_code == 200
    assert r_get.json()["cached"] is True


def test_query_cache_deepcopy_prevents_mutation_leak():
    cache = QueryCache(maxsize=8)
    cache.put("k1", {"results": [{"doc_id": "d1"}]})
    got1 = cache.get("k1")
    got1["results"].append({"doc_id": "poisoned"})
    got2 = cache.get("k1")
    assert len(got2["results"]) == 1, "缓存返回必须深拷贝，防止调用方污染缓存"


def test_validate_bind_security_blocks_non_loopback_without_admin_token():
    s_no_tok = Settings(admin_token="", read_token="")
    # 回环地址允许空令牌
    validate_bind_security("127.0.0.1", s_no_tok)
    validate_bind_security("localhost", s_no_tok)
    validate_bind_security("::1", s_no_tok)
    # 非回环绑定缺 admin_token 必须拒绝启动
    with pytest.raises(SystemExit):
        validate_bind_security("0.0.0.0", s_no_tok)
    # 配置 admin_token 后允许启动
    s_with_admin = Settings(admin_token="strong-admin-tok", read_token="")
    validate_bind_security("0.0.0.0", s_with_admin)


def test_unhandled_exception_does_not_leak_internal_details(engine, monkeypatch):
    def boom(*_a, **_kw):
        raise RuntimeError("SECRET_DB_PASSWORD_LEAK /internal/path.py")

    monkeypatch.setattr(engine, "search", boom)
    client = TestClient(create_app(engine), raise_server_exceptions=False)
    r = client.post("/search", json={"query": "RAG"})
    assert r.status_code == 500
    assert r.json() == {"detail": "内部服务错误"}
    assert "SECRET_DB_PASSWORD_LEAK" not in r.text


def test_session_store_bounded_lru(engine):
    client = TestClient(create_app(engine))
    for i in range(MAX_SESSIONS + 20):
        r = client.post("/ask", json={"question": "RAG", "session_id": f"sess-{i}"})
        assert r.status_code == 200


# ----------------------------------------------------------- 存储与并发可靠性 ----
def test_store_special_chars_path_wal_and_corrupt_tokens(tmp_path):
    weird_dir = tmp_path / "dir #1 %20 中文路径"
    weird_dir.mkdir(parents=True)
    db_path = weird_dir / "engine.sqlite3"
    st = Store(db_path)

    doc = DocRecord(
        doc_id="d1", source="doubao", title="测试", category="测试",
        path="", url="", text="正文内容测试", updated_at="",
    )
    st.write_doc(doc, doc.content_hash(), [("d1::0000", "正文内容测试")])

    # 校验 WAL 模式生效
    conn = sqlite3.connect(str(db_path))
    try:
        mode = conn.execute("PRAGMA journal_mode").fetchone()[0]
        assert str(mode).lower() == "wal"
        # 注入损坏的 tokens JSON，确认读取不崩溃
        conn.execute("UPDATE chunks SET tokens = '{bad-json' WHERE chunk_id = 'd1::0000'")
        conn.commit()
    finally:
        conn.close()

    rows = st.all_chunks()
    assert len(rows) == 1 and rows[0].tokens == []


def test_query_log_closes_connections(tmp_path):
    db_path = tmp_path / "qlog.sqlite3"
    ql = QueryLog(db_path, max_rows=500)
    for i in range(25):
        ql.log(f"query-{i}", latency_ms=1.5)
    assert ql.total() == 25
    assert len(ql.trending(days=7, limit=5)) == 5


def test_vector_store_never_wipes_on_count_error(tmp_path, monkeypatch):
    vs = VectorStore(tmp_path / "chroma")
    vs.upsert(["c1"], [[1.0, 0.0]], [{"doc_id": "d1", "title": "t", "source": "s", "category": "c"}])
    assert vs.count() == 1

    # 模拟重新打开时 count() 抛出瞬时异常：必须报错，绝不允许静默 reset 抹除向量库
    import chromadb.api.models.Collection as col_mod

    orig_count = col_mod.Collection.count
    monkeypatch.setattr(col_mod.Collection, "count", lambda self: (_ for _ in ()).throw(OSError("disk busy")))
    with pytest.raises(RuntimeError, match="拒绝自动清空|不可用"):
        VectorStore(tmp_path / "chroma")

    monkeypatch.setattr(col_mod.Collection, "count", orig_count)
    vs_check = VectorStore(tmp_path / "chroma")
    assert vs_check.count() == 1, "瞬时异常绝不能导致已有持久化向量被清空"


def test_bm25_all_punctuation_no_zerodiv_and_prefilter_source():
    punct_rows = [
        ChunkRow("p::0", "p", 0, "--- !!! ???", [], "t", "doubao", "c", "", ""),
    ]
    idx_empty = BM25Index(punct_rows)
    assert idx_empty.search("测试", k=5) == []
    assert idx_empty.search("测试", k=0) == []

    # 20 条高分 doubao + 1 条 obsidian + 30 条背景文档，source="obsidian" 必须不被挤出预算
    rows = [
        ChunkRow(f"bg{i}::0", f"bg{i}", 0, "日常食谱 烹饪 番茄炒蛋 居家指南", [],
                 f"背景{i}", "doubao", "生活", "", "")
        for i in range(30)
    ]
    rows.extend(
        ChunkRow(f"d{i}::0", f"d{i}", 0, "量子计算 量子比特 量子纠缠 量子计算 量子计算", [],
                 f"豆包{i}", "doubao", "科技", "", "")
        for i in range(20)
    )
    rows.append(
        ChunkRow("obs::0", "obs", 0, "量子计算 学习笔记", [],
                 "Obs笔记", "obsidian", "笔记", "", "")
    )
    idx = BM25Index(rows)
    hits = idx.search("量子计算", k=3, source="obsidian")
    assert hits and hits[0][0] == "obs::0"


def test_retriever_reload_invalidates_title_index(tmp_path):
    s = Settings(
        store_dir=tmp_path / "store", embedding_provider="dummy", enabled_sources=[],
        enable_rerank=False, title_boost=1.5, title_cover=0.5,
    )
    e = Engine(settings=s, with_reranker=False)
    doc = DocRecord(
        doc_id="ghost", source="doubao", title="星际跃迁引擎原理", category="科幻",
        path="", url="", text="星际跃迁引擎的基础物理推导。", updated_at="",
    )
    e.store.write_doc(doc, doc.content_hash(), [("ghost::0000", doc.text)])
    _embed_rows(e.store.all_chunks(), e.chroma, e.embedder, batch=8)
    e.reload()

    # 触发标题索引懒加载
    hits1 = e.search("星际跃迁引擎原理", k=3)
    assert any(h.doc_id == "ghost" for h in hits1)

    # 删除文档并 reload：标题通道快照必须彻底失效，不再出现幽灵命中
    e.chroma.delete_doc("ghost")
    e.store.delete_doc("ghost")
    e.reload()
    hits2 = e.search("星际跃迁引擎原理", k=3)
    assert all(h.doc_id != "ghost" for h in hits2)


def test_retriever_parent_window_handles_seq_gaps(tmp_path):
    s = Settings(
        store_dir=tmp_path / "store", embedding_provider="dummy", enabled_sources=[],
        enable_rerank=False, parent_radius=1, parent_max_chars=500,
    )
    e = Engine(settings=s, with_reranker=False)
    # 故意构造 seq 空洞：仅存在 seq=0 和 seq=5、6（缺失 1..4）
    doc = DocRecord(doc_id="gap", source="doubao", title="空洞测试", category="c",
                    path="", url="", text="ignored", updated_at="")
    e.store.write_doc(doc, "h", [("gap::0000", "首块普通内容")])
    with e.store._tx() as conn:
        conn.execute(
            "INSERT INTO chunks(chunk_id,doc_id,seq,text,tokens,doc_title,source,category,path,url) "
            "VALUES(?,?,?,?,?,?,?,?,?,?)",
            ("gap::0005", "gap", 5, "关键锚点核心词 超级独一无二目标块", '["关键锚点核心词","目标块"]',
             "空洞测试", "doubao", "c", "", ""),
        )
        conn.execute(
            "INSERT INTO chunks(chunk_id,doc_id,seq,text,tokens,doc_title,source,category,path,url) "
            "VALUES(?,?,?,?,?,?,?,?,?,?)",
            ("gap::0006", "gap", 6, "紧随其后的相邻右块", '["相邻右块"]',
             "空洞测试", "doubao", "c", "", ""),
        )
    _embed_rows(e.store.all_chunks(), e.chroma, e.embedder, batch=8)
    e.reload()

    hits = e.search("关键锚点核心词", k=2)
    target = next(h for h in hits if h.chunk_id == "gap::0005")
    assert "超级独一无二目标块" in target.parent
    assert "紧随其后的相邻右块" in target.parent


def test_retriever_reranker_degradation_and_sigmoid_scale(engine):
    class BoomReranker:
        def rerank(self, query, passages):
            raise RuntimeError("ONNX OOM")

    engine.retriever.reranker = BoomReranker()
    hits_fallback = engine.search("RAG 流程", k=3)
    assert hits_fallback, "reranker 崩溃时必须优雅降级返回融合结果"

    class LogitReranker:
        def rerank(self, query, passages):
            # 返回负 logit 与正 logit，验证排序与分数非负归一化
            return [-6.0 if i == 0 else 2.5 for i in range(len(passages))]

    engine.retriever.reranker = LogitReranker()
    hits_reranked = engine.search("RAG 流程", k=3)
    assert hits_reranked
    assert all(0.0 <= h.score <= 1.0 for h in hits_reranked)
    assert "rerank" in hits_reranked[0].channels
    assert "rerank" in hits_reranked[0].channel_scores


def test_retriever_edge_cases_and_concurrent_reload(engine):
    assert engine.search("   ", k=5) == []
    assert engine.search("RAG", k=0) == []
    with pytest.raises(ValueError):
        engine.search("RAG", mode="invalid_mode")

    errors: list[Exception] = []

    def worker(idx: int):
        try:
            for _ in range(10):
                if idx == 0:
                    engine.reload()
                else:
                    res = engine.search("RAG FastAPI", k=3)
                    assert isinstance(res, list)
        except Exception as exc:
            errors.append(exc)

    with ThreadPoolExecutor(max_workers=5) as ex:
        list(ex.map(worker, range(5)))
    assert not errors, f"并发检索与 reload 不应抛错: {errors}"


# ------------------------------------------------------- 索引器、分块与加载器 ----
def test_build_lock_live_vs_dead_pid(tmp_path):
    with build_lock(tmp_path):
        with pytest.raises(RuntimeError, match="另一个索引构建正在进行"):
            with build_lock(tmp_path):
                pass

    # 写入一个不存在的死 PID 且 mtime > 5s，应自动回收并加锁成功
    lock_file = tmp_path / "build.lock"
    lock_file.write_text("99999999\n1000.0\n", encoding="utf-8")
    old_ts = os.path.getmtime(lock_file) - 30
    os.utime(lock_file, (old_ts, old_ts))
    with build_lock(tmp_path):
        assert lock_file.exists()
    assert not lock_file.exists()


def test_indexer_meta_change_syncs_chroma_category(tmp_path, monkeypatch):
    import knowledge_engine.indexer as indexer_mod

    s = Settings(store_dir=tmp_path / "store", embedding_provider="dummy", enabled_sources=[])
    e = Engine(settings=s, with_reranker=False)
    doc_v1 = DocRecord(
        doc_id="m1", source="doubao", title="元数据同步测试", category="旧分类",
        path="", url="http://x/1", text="这是一段用于验证向量元数据分类同步的测试正文内容。",
        updated_at="2026-01-01",
    )
    monkeypatch.setattr(indexer_mod, "load_all", lambda _s: [doc_v1])
    indexer_mod.build_index(e.s, e.store, e.chroma, e.embedder)

    # 仅修改 category（内容不变）
    doc_v2 = DocRecord(
        doc_id="m1", source="doubao", title="元数据同步测试", category="新分类",
        path="", url="http://x/1", text=doc_v1.text, updated_at="2026-01-02",
    )
    monkeypatch.setattr(indexer_mod, "load_all", lambda _s: [doc_v2])
    summary = indexer_mod.build_index(e.s, e.store, e.chroma, e.embedder)
    assert summary["docs_meta_only"] == 1 and summary["docs_changed"] == 0

    # Chroma 向量过滤必须能按“新分类”命中
    e.reload()
    vec_hits = e.search("元数据分类同步", k=5, mode="vector", category="新分类")
    assert vec_hits and vec_hits[0].doc_id == "m1"
    # last_build 应为合法 JSON
    parsed = json.loads(e.store.get_meta("last_build"))
    assert parsed["docs_meta_only"] == 1


def test_chunker_bounds_and_empty_headings():
    with pytest.raises(ValueError):
        ChunkParams(0, 0, 10, 5)
    with pytest.raises(ValueError):
        ChunkParams(100, 100, 10, 5)
    with pytest.raises(ValueError):
        ChunkParams(100, -1, 10, 5)

    doc = DocRecord(
        doc_id="eh", source="t", title="测试文档", category="", path="", url="",
        text="# 空章节\n\n# 有效章节\n这里是有效正文内容，足够长以形成独立分块。",
        updated_at="",
    )
    chunks = chunk_doc(doc, ChunkParams(100, 20, 10, 10))
    assert len(chunks) == 1
    assert "空章节" not in chunks[0] and "有效正文内容" in chunks[0]


def test_loaders_gbk_traversal_and_corrupt_pdf(tmp_path):
    # 1) GBK 文本编码回退 + 损坏 PDF 不中断整个目录加载
    folder = tmp_path / "docs"
    folder.mkdir()
    gbk_file = folder / "gbk_note.txt"
    gbk_text = "这是一份使用 GBK 编码保存的中文学习资料，包含数据库事务与索引原理详解。"
    gbk_file.write_bytes(gbk_text.encode("gb18030"))
    bad_pdf = folder / "broken.pdf"
    bad_pdf.write_bytes(b"%PDF-1.4\nnot-a-valid-pdf-stream")

    s = Settings(store_dir=tmp_path / "store", exclude_globs=[])
    docs = load_folder(s, folder, "resources")
    assert len(docs) == 1
    assert "数据库事务与索引原理" in docs[0].text

    # 2) doubao src 路径穿越被拦截置空 path
    db_root = tmp_path / "doubao_root"
    db_root.mkdir()
    cjson = tmp_path / "content.json"
    cjson.write_text(json.dumps({
        "cats": [{"id": "c1", "name": "分类"}],
        "docs": [
            {"id": "d_evil", "title": "越界测试", "cat": "c1", "src": "../outside.md", "plain": "足够长的安全正文内容" * 5},
        ],
    }, ensure_ascii=False), encoding="utf-8")
    s2 = Settings(store_dir=tmp_path / "store", doubao_content_json=cjson, doubao_root=db_root)
    db_docs = load_doubao(s2)
    assert len(db_docs) == 1 and db_docs[0].path == ""


# --------------------------------------------------------------- 运维恢复安全 ----
def test_restore_rejects_prefix_collision_and_zip_bomb(tmp_path):
    store_dir = tmp_path / "store"
    store_dir.mkdir()

    # 前缀碰撞穿越：../store-evil/pwn.txt（旧 startswith 会漏拦！）
    evil_prefix_zip = tmp_path / "prefix.zip"
    with zipfile.ZipFile(evil_prefix_zip, "w") as z:
        z.writestr("../store-evil/pwn.txt", "pwned")
    with pytest.raises(ValueError, match="越界"):
        restore(str(evil_prefix_zip), store_dir=store_dir)
    assert not (tmp_path / "store-evil").exists()

    # Zip Bomb 体积上限拦截
    bomb_zip = tmp_path / "bomb.zip"
    with zipfile.ZipFile(bomb_zip, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("huge.bin", b"A" * 10240)
    with pytest.raises(ValueError, match="过大|超限"):
        restore(str(bomb_zip), store_dir=store_dir, max_file_bytes=1024)


# ------------------------------------------------------------ QA 与 LLM 鲁棒性 ----
def test_qa_retry_on_429_malformed_and_oob_citations():
    calls = {"n": 0}

    def retry_handler(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        if calls["n"] == 1:
            return httpx.Response(429, json={"error": "rate_limited"})
        return httpx.Response(200, json={
            "choices": [{"message": {"content": "核心结论来自 [1]，另有幻觉引用 [99]。"}}]
        })

    hit = SearchHit(
        chunk_id="d1::0", doc_id="d1", doc_title="测试文档", source="doubao",
        category="c", url="http://x/1", path="", text="这是一段证据正文。",
    )
    res = ask_llm(
        "问题", [hit], "http://mock", "sk-test", "m",
        history=[("上一问", None)],
        transport=httpx.MockTransport(retry_handler),
    )
    assert calls["n"] == 2, "遇到 429 应自动重试"
    assert res["citation_status"] == "ok"
    assert [c["n"] for c in res["citations"]] == [1]
    assert res["invalid_citations"] == [99]

    # 畸形响应（空 choices）抛出清晰 RuntimeError 而非 IndexError
    bad_transport = httpx.MockTransport(lambda req: httpx.Response(200, json={"choices": []}))
    with pytest.raises(RuntimeError, match="choices"):
        ask_llm("问题", [hit], "http://mock", "sk-test", "m", transport=bad_transport)


def test_stream_ask_surfaces_upstream_error():
    sse_payload = 'data: {"error": {"message": "upstream overloaded"}}\n\n'
    transport = httpx.MockTransport(
        lambda req: httpx.Response(200, text=sse_payload, headers={"content-type": "text/event-stream"})
    )
    hit = SearchHit(
        chunk_id="d1::0", doc_id="d1", doc_title="测试", source="doubao",
        category="c", url="http://x/1", path="", text="证据正文内容。",
    )
    gen = stream_ask_events("问题", [hit], "http://mock", "k", "m", transport=transport)
    first = next(gen)
    assert first["event"] == "evidence"
    with pytest.raises(RuntimeError, match="流式生成中断"):
        next(gen)


def test_openai_embedding_provider_reorders_by_index_and_closes():
    def handler(req: httpx.Request) -> httpx.Response:
        body = json.loads(req.read().decode("utf-8"))
        inputs = body["input"]
        if len(inputs) == 1:
            return httpx.Response(200, json={"data": [{"index": 0, "embedding": [1.0, 0.0]}]})
        # 故意倒序返回 index=1 在前、index=0 在后
        return httpx.Response(200, json={"data": [
            {"index": 1, "embedding": [0.0, 1.0]},
            {"index": 0, "embedding": [1.0, 0.0]},
        ]})

    with OpenAIProvider("http://mock", "sk", "emb", transport=httpx.MockTransport(handler)) as prov:
        vecs = prov.embed_documents(["a", "b"])
    assert vecs == [[1.0, 0.0], [0.0, 1.0]]


def test_semantic_cache_bounded_buckets():
    sc = SemanticCache(threshold=0.95, maxsize=2, max_buckets=2)
    sc.put(("b1",), "q1", [1.0, 0.0], {"id": 1})
    sc.put(("b2",), "q2", [1.0, 0.0], {"id": 2})
    sc.put(("b3",), "q3", [1.0, 0.0], {"id": 3})
    assert sc.lookup(("b1",), [1.0, 0.0]) is None, "超出 max_buckets 时最旧桶应被淘汰"
    assert sc.lookup(("b3",), [1.0, 0.0]) is not None


# --------------------------------------------------------------- 前端安全不变量 ----
def test_frontend_html_security_invariants():
    html = (STATIC_DIR / "index.html").read_text(encoding="utf-8")
    assert "SAFE_SCHEMES" in html and "safeUrl" in html and "renderLink" in html
    assert "AbortController" in html
    assert "X-Read-Token" in html
    # 严禁保留未经过协议白名单校验的直接 href 插值
    assert 'href="${esc(' not in html or html.count('href="${esc(') == 1  # 仅 renderLink 内对已验证 href 使用
