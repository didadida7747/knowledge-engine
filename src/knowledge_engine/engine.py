"""Engine：把 store / chroma / embedder / bm25 / reranker / retriever 装配到一起。"""
from __future__ import annotations

import logging

from .bm25 import BM25Index
from .config import Settings, load_settings
from .indexer import build_index
from .retriever import HybridRetriever
from .store import Store
from .vector import VectorStore, make_provider, make_reranker

log = logging.getLogger(__name__)


class Engine:
    """CLI 与 API 共用的运行时；索引重建后调 reload()。"""

    def __init__(self, settings: Settings | None = None, with_reranker: bool = True):
        self.s = settings or load_settings()
        self.s.store_dir.mkdir(parents=True, exist_ok=True)
        self.store = Store(self.s.db_path)
        self.chroma = VectorStore(self.s.chroma_dir)
        self.embedder = make_provider(self.s)
        self.reranker = make_reranker(self.s) if with_reranker else None
        self.retriever = HybridRetriever(
            self.s, self.store, self.chroma, self.embedder, BM25Index(self.store.all_chunks()),
            self.reranker,
        )

    # ---- 索引 ----
    def build(self, full: bool = False) -> dict:
        summary = build_index(self.s, self.store, self.chroma, self.embedder, full=full)
        self.retriever.reload()
        return summary

    def reload(self):
        self.retriever.reload()

    # ---- 检索 / 问答 ----
    def search(self, query: str, k: int | None = None, source: str | None = None,
               category: str | None = None, mode: str = "hybrid",
               query_vector: list[float] | None = None,
               trace_out: dict | None = None) -> list:
        return self.retriever.search(query, k=k, source=source, category=category,
                                     mode=mode, query_vector=query_vector,
                                     trace_out=trace_out)

    def ask(self, question: str, k: int | None = None, source: str | None = None,
            category: str | None = None, history: list | None = None) -> dict:
        s = self.s
        hits = self.retriever.search(question, k=k or s.final_top_k, source=source,
                                     category=category)
        # 证据按文档去重：同一篇的多个块只保留最相关的一块，列表更有多样性
        seen: set[str] = set()
        deduped = []
        for h in hits:
            if h.doc_id in seen:
                continue
            seen.add(h.doc_id)
            deduped.append(h)
        hits = deduped
        if not hits:
            return {"question": question, "answer": "资料库中没有检索到与问题相关的内容。",
                    "citations": [], "mode": "no-evidence"}
        if not s.qa_model or not s.openai_base_url:
            # 未配置 LLM：退化为「仅检索」模式，直接返回证据列表
            return {
                "question": question, "mode": "retrieval-only",
                "answer": "",
                "evidence": [
                    {"n": i, "title": h.doc_title, "source": h.source, "snippet": h.snippet,
                     "url": h.url, "path": h.path, "score": h.score}
                    for i, h in enumerate(hits, 1)
                ],
            }
        from .qa import ask_llm

        result = ask_llm(question, hits, s.openai_base_url, s.openai_api_key,
                         s.qa_model, s.qa_max_context_chars, s.qa_temperature,
                         history=history, compress=s.qa_sentence_compress)
        result["question"] = question
        return result
