"""BM25 关键词检索路（jieba 搜索引擎模式分词 + rank_bm25）。"""
from __future__ import annotations

import re

import jieba
from rank_bm25 import BM25Okapi

jieba.setLogLevel(60)  # 关掉建词典前缀缓存日志
_jieba_ready = False


def tokenize(text: str) -> list[str]:
    """搜索引擎模式分词，过滤空白与无字母/汉字的纯标点碎片（如 3-2-1 切出的 -）。"""
    global _jieba_ready
    if not _jieba_ready:
        import os

        dict_path = os.path.join(os.path.dirname(__file__), "user_dict.txt")
        if os.path.exists(dict_path):
            jieba.load_userdict(dict_path)
        _jieba_ready = True
    out = []
    for t in jieba.cut_for_search(text):
        t = t.strip().lower()
        if t and not t.isspace() and re.search(r"[\w\u4e00-\u9fff]", t):
            out.append(t)
    return out


class BM25Index:
    """内存索引：从 store 的 chunks（含缓存 tokens）构建，秒级重建。"""

    def __init__(self, chunk_rows):
        self.ids: list[str] = []
        tokens_corpus: list[list[str]] = []
        for r in chunk_rows:
            self.ids.append(r.chunk_id)
            tokens_corpus.append(r.tokens or tokenize(r.text))
        self._bm25 = BM25Okapi(tokens_corpus) if self.ids else None

    def search(self, query: str, k: int = 10) -> list[tuple[str, float]]:
        """返回 [(chunk_id, bm25 分数)]，分数越高越相关。"""
        if not self._bm25:
            return []
        scores = self._bm25.get_scores(tokenize(query))
        order = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:k]
        return [(self.ids[i], float(scores[i])) for i in order if scores[i] > 0]
