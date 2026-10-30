"""共享 fixture：用 DummyProvider + 手工语料构建内存级引擎，不碰真实数据源。"""
from __future__ import annotations

import pytest

from knowledge_engine.chunker import chunk_doc
from knowledge_engine.config import Settings
from knowledge_engine.engine import Engine
from knowledge_engine.indexer import _embed_rows, chunk_params
from knowledge_engine.schemas import DocRecord
from knowledge_engine.store import ChunkRow

DOCS = [
    DocRecord(
        doc_id="d001", source="doubao", title="RAG 检索增强生成入门",
        category="AI学习", path="", url="http://site#/doc/d001", updated_at="",
        text="# 概念\nRAG 是检索增强生成，先检索知识库再用大模型生成回答。\n"
             "# 流程\n分块、向量化、检索、重排、生成五步。引用要标注出处。",
    ),
    DocRecord(
        doc_id="d002", source="doubao", title="FastAPI 快速上手",
        category="AI学习", path="", url="http://site#/doc/d002", updated_at="",
        text="FastAPI 是 Python 的异步 Web 框架，用 Pydantic 做参数校验，"
             "uvicorn 启动，自动生成 OpenAPI 文档。",
    ),
    DocRecord(
        doc_id="d003", source="doubao", title="WSL2 开发环境配置",
        category="工具链", path="", url="http://site#/doc/d003", updated_at="",
        text="WSL2 让 Windows 直接跑 Ubuntu 子系统，适合做 Linux 开发环境，"
             "配合 VSCode Remote 插件体验极佳。",
    ),
    DocRecord(
        doc_id="d004", source="obsidian", title="六级备考规划",
        category="学业", path="", url="obsidian://open?vault=new&file=六级", updated_at="",
        text="六级考试重点是听力和阅读，词汇量要求 5500，"
             "建议每天精听 30 分钟，真题刷三遍。",
    ),
]


@pytest.fixture()
def engine(tmp_path: __import__("pathlib").Path):
    s = Settings(
        store_dir=tmp_path / "store",
        embedding_provider="dummy",
        enabled_sources=[],          # 不加载真实四库
        enable_rerank=False,
        chunk_size=120, chunk_overlap=20, min_chunk_chars=20, max_chunks_per_doc=50,
        retrieve_top_k=10, final_top_k=5, rrf_k=60,
    )
    e = Engine(settings=s, with_reranker=False)
    # 手工灌入测试语料，走与真实构建完全相同的分块/存储/嵌入路径
    rows = []
    for d in DOCS:
        pieces = chunk_doc(d, chunk_params(s))
        cids = [(f"{d.doc_id}::{i:04d}", t) for i, t in enumerate(pieces)]
        e.store.write_doc(d, d.content_hash(), cids)
        rows.extend(
            ChunkRow(chunk_id=cid, doc_id=d.doc_id, seq=i, text=t, tokens=[],
                     doc_title=d.title, source=d.source, category=d.category,
                     path=d.path, url=d.url)
            for i, (cid, t) in enumerate(cids)
        )
    _embed_rows(rows, e.chroma, e.embedder, batch=8)
    e.reload()
    return e
