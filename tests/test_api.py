from fastapi.testclient import TestClient

from knowledge_engine.server import create_app


def test_api_endpoints(engine):
    app = create_app(engine)
    client = TestClient(app)

    r = client.get("/health")
    assert r.status_code == 200 and r.json()["status"] == "ok"

    r = client.get("/stats")
    body = r.json()
    assert body["total_docs"] == 4
    assert "doubao" in body["per_source"]
    assert "cache" in body

    r = client.post("/search", json={"query": "RAG 检索流程", "k": 3})
    assert r.status_code == 200
    body = r.json()
    assert body["total"] >= 1 and body["latency_ms"] >= 0
    first = body["results"][0]
    for key in ("doc_title", "source", "url", "snippet", "channel_scores"):
        assert key in first

    r = client.get("/search", params={"q": "WSL2", "k": 2})
    assert r.status_code == 200 and r.json()["total"] >= 1

    # 未配置 LLM → 检索模式：返回证据列表而非编造答案
    r = client.post("/ask", json={"question": "RAG 的五步流程是什么"})
    body = r.json()
    assert body["mode"] == "retrieval-only"
    assert body["evidence"] and body["evidence"][0]["n"] == 1


def test_search_cache(engine):
    client = TestClient(create_app(engine))
    r1 = client.post("/search", json={"query": "六级 备考"})
    r2 = client.post("/search", json={"query": "六级 备考"})
    assert r1.json()["cached"] is False
    assert r2.json()["cached"] is True
    assert r1.json()["results"] == r2.json()["results"]


def test_category_filter(engine):
    client = TestClient(create_app(engine))
    r = client.post("/search", json={"query": "FastAPI 异步框架", "category": "AI学习", "k": 10})
    hits = r.json()["results"]
    assert hits and all(h["category"] == "AI学习" for h in hits)
    assert any(h["doc_id"] == "d002" for h in hits)

    # 分类过滤必须把 AI学习 的文档挡在外面（向量路可能带弱相似的噪声，但不含 d002）
    r = client.post("/search", json={"query": "FastAPI 异步框架", "category": "学业", "k": 10})
    assert all(h["doc_id"] != "d002" for h in r.json()["results"])


def test_source_filter_efficiency(engine):
    """source 过滤后不应被其他来源占满预算。"""
    client = TestClient(create_app(engine))
    r = client.post("/search", json={"query": "英语 听力 词汇", "source": "obsidian", "k": 10})
    hits = r.json()["results"]
    assert hits and all(h["source"] == "obsidian" for h in hits)


def test_ui_and_trending(engine):
    client = TestClient(create_app(engine))

    r = client.get("/ui")
    assert r.status_code == 200 and "四库统一知识引擎" in r.text

    r = client.get("/", follow_redirects=False)
    assert r.status_code in (301, 302, 307)

    client.post("/search", json={"query": "六级 备考"})
    r = client.get("/stats/trending")
    body = r.json()
    assert body["days"] == 7
    assert body["items"] and body["items"][0]["query"] == "六级 备考"


def test_ask_stream(engine):
    client = TestClient(create_app(engine))
    r = client.post("/ask/stream", json={"question": "RAG 流程"})
    assert r.status_code == 200
    assert "text/event-stream" in r.headers["content-type"]
    assert "event: evidence" in r.text
    assert "event: done" in r.text
    assert "retrieval-only" in r.text  # 测试环境未配 LLM


def test_related_endpoint(engine):
    client = TestClient(create_app(engine))
    r = client.get("/related", params={"doc_id": "d001", "k": 5})
    assert r.status_code == 200
    body = r.json()
    assert body["doc_id"] == "d001"
    ids = [x["doc_id"] for x in body["related"]]
    assert "d001" not in ids, "相关笔记必须排除自身"
    assert all("sim" in x and "title" in x for x in body["related"])

    r = client.get("/related", params={"doc_id": "不存在"})
    assert r.status_code == 404


def test_semantic_cache(engine):
    engine.s.semantic_cache = True  # 默认关，测试显式打开
    client = TestClient(create_app(engine))

    r1 = client.post("/search", json={"query": "FastAPI 参数校验"})
    assert r1.json()["cached"] is False
    # 措辞略变（非精确匹配）→ 应命中语义缓存
    r2 = client.post("/search", json={"query": "FastAPI 参数校验！"})
    body = r2.json()
    assert body["cached"] != False, "相似 query 应命中语义缓存"
    assert str(body["cached"]).startswith("semantic")
    assert [x["chunk_id"] for x in body["results"]] == \
           [x["chunk_id"] for x in r1.json()["results"]]


def test_parent_in_api_results(engine):
    client = TestClient(create_app(engine))
    r = client.post("/search", json={"query": "RAG 五步", "k": 2})
    first = r.json()["results"][0]
    assert "parent" in first and first["parent"]


def test_admin_token_guard(engine, monkeypatch):
    engine.s.admin_token = "secret-token"
    client = TestClient(create_app(engine))
    assert client.post("/admin/reload").status_code == 401
    assert client.post("/admin/reload", headers={"X-Admin-Token": "wrong"}).status_code == 401
    assert client.post("/admin/reload", headers={"X-Admin-Token": "secret-token"}).status_code == 200
    # 常规检索端点不受影响
    assert client.post("/search", json={"query": "RAG"}).status_code == 200


def test_search_trace_and_digest(engine):
    """管线可视化与本库直答卡：让检索深度可见。"""
    client = TestClient(create_app(engine))
    r = client.post("/search", json={"query": "RAG 检索流程", "k": 3})
    body = r.json()
    t = body["trace"]
    assert t["fused"] >= 1 and t["returned"] >= 1
    assert "bm25_candidates" in t and "noise_top" in t and t["mmr_lambda"] == 0.7
    d = body["digest"]
    assert d["doc_id"] == "d001" and d["text"] and d["url"].endswith("#/doc/d001")


def test_group_by_doc(engine):
    client = TestClient(create_app(engine))
    r = client.post("/search", json={"query": "RAG 备份 六级", "k": 10, "group_by_doc": True})
    hits = r.json()["results"]
    ids = [h["doc_id"] for h in hits]
    assert len(ids) == len(set(ids)), "group_by_doc 后不应有重复文档"


def test_ask_session_memory(engine, monkeypatch):
    """多轮会话：历史进入 LLM 调用；检索问题用改写后的独立问题。"""
    import knowledge_engine.qa as qa_mod

    engine.s.qa_model = "test-model"
    engine.s.openai_base_url = "http://mock"
    engine.s.openai_api_key = "k"

    seen = {"rewrite_arg": None, "history": None}

    def fake_rewrite(question, history, *a, **kw):
        seen["rewrite_arg"] = (question, list(history))
        return "幽门螺杆菌怎么治疗"

    def fake_ask_llm(question, hits, *a, **kw):
        seen["history"] = kw.get("history")
        return {"answer": "三联疗法 [1]", "mode": "llm",
                "citations": [{"n": 1, "doc_id": hits[0].doc_id, "title": hits[0].doc_title,
                               "source": "doubao", "url": hits[0].url, "path": ""}]}

    monkeypatch.setattr(qa_mod, "rewrite_standalone", fake_rewrite)
    monkeypatch.setattr(qa_mod, "ask_llm", fake_ask_llm)

    client = TestClient(create_app(engine))
    r1 = client.post("/ask", json={"question": "肠胃不舒服怎么回事", "session_id": "s1"})
    assert r1.status_code == 200
    assert seen["rewrite_arg"] is None  # 无历史不改写

    r2 = client.post("/ask", json={"question": "它怎么治疗", "session_id": "s1"})
    body = r2.json()
    assert body["rewritten_from"] == "它怎么治疗"
    assert body["search_query"] == "幽门螺杆菌怎么治疗"
    assert seen["rewrite_arg"][0] == "它怎么治疗"
    assert len(seen["rewrite_arg"][1]) == 1 and seen["rewrite_arg"][1][0][0] == "肠胃不舒服怎么回事"
    # 历史存的是用户原始问题与上轮回答（供 LLM 理解指代），而非改写后的检索问题
    assert seen["history"] and seen["history"][0][0] == "肠胃不舒服怎么回事"
