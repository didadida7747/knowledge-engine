"""BM25 关键词检索路（jieba 搜索引擎模式分词 + rank_bm25）。"""
from __future__ import annotations

import os
import re
import threading

import jieba
import numpy as np
from rank_bm25 import BM25Okapi

jieba.setLogLevel(60)  # 关掉建词典前缀缓存日志
_JIEBA_LOCK = threading.Lock()
_jieba_ready = False
_VALID_TOKEN_RE = re.compile(r"[\w\u4e00-\u9fff]")


def _ensure_jieba() -> None:
    global _jieba_ready
    if _jieba_ready:
        return
    with _JIEBA_LOCK:
        if _jieba_ready:
            return
        dict_path = os.path.join(os.path.dirname(__file__), "user_dict.txt")
        if os.path.exists(dict_path):
            jieba.load_userdict(dict_path)
        _jieba_ready = True


def tokenize(text: str) -> list[str]:
    """搜索引擎模式分词，过滤空白与无字母/汉字的纯标点碎片（如 3-2-1 切出的 -）。"""
    if not text:
        return []
    _ensure_jieba()
    out: list[str] = []
    for t in jieba.cut_for_search(text):
        t = t.strip().lower()
        if t and not t.isspace() and _VALID_TOKEN_RE.search(t):
            out.append(t)
    return out


class BM25Index:
    """内存索引：从 store 的 chunks（含缓存 tokens）构建，秒级重建。

    同时保存轻量 source/category 平行数组，支持过滤条件下先过滤再取 Top-K，
    避免后过滤挤占召回预算；使用 numpy argpartition 实现 O(N) Top-K 选排。
    """

    def __init__(self, chunk_rows):
        self.ids: list[str] = []
        self._sources: list[str] = []
        self._categories: list[str] = []
        tokens_corpus: list[list[str]] = []
        total_tokens = 0
        for r in chunk_rows:
            toks = r.tokens if r.tokens else tokenize(r.text)
            self.ids.append(r.chunk_id)
            self._sources.append(getattr(r, "source", "") or "")
            self._categories.append(getattr(r, "category", "") or "")
            tokens_corpus.append(toks)
            total_tokens += len(toks)
        # 全部文档 tokens 为空时 avgdl==0，rank_bm25 会触发 ZeroDivisionError
        self._bm25 = BM25Okapi(tokens_corpus) if (self.ids and total_tokens > 0) else None

    def search(self, query: str, k: int = 10, source: str | None = None,
               category: str | None = None) -> list[tuple[str, float]]:
        """返回 [(chunk_id, bm25 分数)]，分数越高越相关。"""
        if not self._bm25 or k <= 0:
            return []
        qtokens = tokenize(query)
        if not qtokens:
            return []
        scores = np.asarray(self._bm25.get_scores(qtokens), dtype=np.float64)
        pos_idx = np.flatnonzero(scores > 0.0)
        if pos_idx.size == 0:
            return []

        if source or category:
            filtered = [
                int(i) for i in pos_idx
                if (not source or self._sources[int(i)] == source)
                and (not category or self._categories[int(i)] == category)
            ]
            if not filtered:
                return []
            pos_idx = np.asarray(filtered, dtype=np.intp)

        if pos_idx.size > k:
            sub_scores = scores[pos_idx]
            part = np.argpartition(sub_scores, -k)[-k:]
            top_idx = pos_idx[part]
        else:
            top_idx = pos_idx

        order = top_idx[np.argsort(scores[top_idx])[::-1]]
        return [(self.ids[int(i)], float(scores[int(i)])) for i in order]
