"""混合检索行为验证：双路召回、RRF 融合、引用字段完整性。"""


def test_hybrid_beats_single_channel_for_exact_terms(engine):
    # 精确术语（FastAPI/uvicorn）BM25 强；语义场景向量强；混合都应命中
    hits = engine.search("FastAPI 参数校验", k=5, mode="hybrid")
    assert hits, "应至少命中一条"
    assert hits[0].doc_id == "d002"


def test_semantic_query_hits_vector_channel(engine):
    hits = engine.search("如何准备英语等级考试", k=5, mode="hybrid")
    assert any(h.doc_id == "d004" for h in hits)


def test_citation_fields_present(engine):
    hits = engine.search("RAG 流程", k=3, mode="hybrid")
    assert hits
    h = hits[0]
    for field in ("doc_id", "doc_title", "source", "url", "snippet", "score", "channels"):
        assert getattr(h, field) is not None, f"缺少引用字段 {field}"
    assert h.url.startswith("http") and "#/doc/d001" in h.url
    assert h.snippet  # 高亮片段非空


def test_source_filter(engine):
    hits = engine.search("环境配置", k=10, source="obsidian")
    assert hits and all(h.source == "obsidian" for h in hits)


def test_bm25_and_vector_modes_return_raw_scores(engine):
    bm = engine.search("六级", k=5, mode="bm25")
    vec = engine.search("六级", k=5, mode="vector")
    assert bm and vec
    assert all(0.0 <= h.score for h in bm + vec)


def test_full_rebuild(engine, monkeypatch):
    """full=True 清库分支：清空后重嵌、二次全量幂等。"""
    import knowledge_engine.indexer as indexer
    from conftest import DOCS

    monkeypatch.setattr(indexer, "load_all", lambda s: DOCS)
    s1 = indexer.build_index(engine.s, engine.store, engine.chroma, engine.embedder, full=True)
    assert s1["mode"] == "full" and s1["total_docs"] == 4
    assert engine.store.doc_count() == 4

    s2 = indexer.build_index(engine.s, engine.store, engine.chroma, engine.embedder, full=True)
    assert s2["total_docs"] == 4 and s2["docs_changed"] == 4  # 全量模式重嵌全部
    # 向量库无缺失（自愈对账后应与 SQLite 一致）
    existing = engine.chroma.collection.count()
    assert existing == engine.store.stats()["total_chunks"]

    hits = engine.search("RAG", k=3, mode="hybrid")
    assert hits and hits[0].doc_id == "d001"


def test_parent_window_small_to_big(engine):
    """small-to-big：命中块带相邻块扩展的 parent 窗口，且包含自身文本。"""
    hits = engine.search("RAG 流程 分块", k=3, mode="hybrid")
    assert hits
    h = hits[0]
    assert h.parent, "parent 窗口应非空"
    assert h.text in h.parent or h.text[:50] in h.parent, "parent 应包含命中块本身"


def test_incremental_update(engine, monkeypatch):
    """走真实 build_index 路径验证增量：无变更 → 单篇变更 → 单篇删除。"""
    import knowledge_engine.indexer as indexer
    from conftest import DOCS
    from knowledge_engine.schemas import DocRecord

    monkeypatch.setattr(indexer, "load_all", lambda s: DOCS)
    s1 = indexer.build_index(engine.s, engine.store, engine.chroma, engine.embedder)
    assert s1["docs_changed"] == 0 and s1["docs_deleted"] == 0, "相同内容应零变更"

    modified = [
        DocRecord(doc_id=d.doc_id, source=d.source, title=d.title, category=d.category,
                  path=d.path, url=d.url, updated_at=d.updated_at,
                  text=d.text + ("\n\n补充：评测指标有 Recall@5 与 MRR@10。" if i == 0 else ""))
        for i, d in enumerate(DOCS)
    ]
    monkeypatch.setattr(indexer, "load_all", lambda s: modified)
    s2 = indexer.build_index(engine.s, engine.store, engine.chroma, engine.embedder)
    assert s2["docs_changed"] == 1, "只有文本变化的一篇应被重建"

    # 删除一篇 doubao 文档（d003）；同来源仍有代表，不触发离线保护
    kept = [modified[0], modified[1], modified[3]]
    monkeypatch.setattr(indexer, "load_all", lambda s: kept)
    s3 = indexer.build_index(engine.s, engine.store, engine.chroma, engine.embedder)
    assert s3["docs_deleted"] == 1 and engine.store.doc_count() == 3


def test_offline_source_protection(engine, monkeypatch):
    """来源离线保护：doubao 加载 0 篇（模拟断连）时，不得误删其全部文档。"""
    import knowledge_engine.indexer as indexer
    from conftest import DOCS

    monkeypatch.setattr(indexer, "load_all", lambda s: DOCS)
    indexer.build_index(engine.s, engine.store, engine.chroma, engine.embedder)

    # 模拟 doubao 源"消失"：只返回 obsidian 文档
    obsidian_only = [d for d in DOCS if d.source == "obsidian"]
    monkeypatch.setattr(indexer, "load_all", lambda s: obsidian_only)
    summary = indexer.build_index(engine.s, engine.store, engine.chroma, engine.embedder)

    assert summary["offline_protected_sources"] == ["doubao"], "doubao 应被离线保护"
    assert summary["docs_deleted"] == 0
    assert engine.store.doc_count() == 4, "断连来源的文档必须保留"
