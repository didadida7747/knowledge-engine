"""混合检索：BM25 + 向量 + 标题三路召回 → RRF 融合 → 信噪比加权 → MMR → 可选重排 → 引用拼装。"""
from __future__ import annotations

import fnmatch
import logging
import math
import threading
import time
from functools import lru_cache

from .bm25 import BM25Index, tokenize
from .config import Settings
from .quality import register_score
from .schemas import SOURCE_LABELS, SearchHit
from .store import ChunkRow, Store

log = logging.getLogger(__name__)

_VALID_MODES = frozenset({"hybrid", "bm25", "vector"})


@lru_cache(maxsize=8192)
def _cached_title_tokens(title: str) -> frozenset[str]:
    return frozenset(t for t in tokenize(title) if len(t) > 1)


def _sigmoid(x: float) -> float:
    clamped = max(-60.0, min(60.0, float(x)))
    return 1.0 / (1.0 + math.exp(-clamped))


def _snippet(text: str, query_tokens: list[str], width: int = 200) -> str:
    """返回包含命中词的窗口片段。"""
    low = text.lower()
    pos = -1
    for tok in query_tokens:
        if len(tok) < 2:
            continue
        pos = low.find(tok)
        if pos >= 0:
            break
    if pos < 0:
        return text[:width].strip()
    start = max(0, pos - 60)
    return ("…" if start > 0 else "") + text[start:start + width].strip() + "…"


def _parent_window(parts: list[str], seq: int, radius: int, max_chars: int,
                   hit_idx: int | None = None) -> str:
    """以命中块为中心的窗口：命中块完整保留，剩余预算向两侧扩展（先左后右）。"""
    if not parts:
        return ""
    if hit_idx is None:
        hit_idx = min(max(seq, 0), max(radius, 0))
    if hit_idx < 0:
        hit_idx = 0
    if hit_idx >= len(parts):
        hit_idx = len(parts) - 1
    mid = parts[hit_idx][:max_chars]
    budget = max_chars - len(mid)
    lb = budget // 2
    left: list[str] = []
    i = hit_idx - 1
    while i >= 0 and lb > 20:
        take = parts[i][-lb:]  # 取前块尾部（紧邻命中的内容）
        left.insert(0, take)
        lb -= len(take)
        i -= 1
    rb = budget - sum(len(x) for x in left)
    right: list[str] = []
    i = hit_idx + 1
    while i < len(parts) and rb > 20:
        take = parts[i][:rb]
        right.append(take)
        rb -= len(take)
        i += 1
    return "\n".join([*left, mid, *right])


def _locate_seq_index(window_pairs: list[tuple[int, str]], target_seq: int) -> int:
    """在带真实 seq 的窗口序列中定位命中块下标（兼容 seq 空洞）。"""
    for idx, (s, _) in enumerate(window_pairs):
        if s == target_seq:
            return idx
    # 精确 seq 不存在时回退到最接近的一块
    return min(range(len(window_pairs)), key=lambda i: abs(window_pairs[i][0] - target_seq))


class HybridRetriever:
    def __init__(self, settings: Settings, store: Store, vector_store, embedder, bm25_index, reranker=None):
        self.s = settings
        self.store = store
        self.vector = vector_store
        self.embedder = embedder
        self.bm25 = bm25_index
        self.reranker = reranker
        self._lock = threading.RLock()
        self._path_penalties = [
            (pat, float(w)) for pat, w in (settings.path_penalties or [])
        ]
        # 标题通道三元组快照：统一在 _lock 下原子构建与失效
        self._title_index: dict[str, frozenset[str]] | None = None
        self._first_chunk_ids: dict[str, str] | None = None
        self._title_meta: dict[str, tuple[str, str]] | None = None  # doc_id -> (source, category)

    def _get_title_snapshot(
        self,
    ) -> tuple[dict[str, frozenset[str]], dict[str, str], dict[str, tuple[str, str]]]:
        """线程安全懒加载标题倒排快照（一次读取后原子发布三元组）。"""
        with self._lock:
            if (
                self._title_index is not None
                and self._first_chunk_ids is not None
                and self._title_meta is not None
            ):
                return self._title_index, self._first_chunk_ids, self._title_meta

        docs = self.store.all_docs()
        title_index = {d["doc_id"]: _cached_title_tokens(d["title"]) for d in docs}
        title_meta = {d["doc_id"]: (d.get("source", ""), d.get("category", "")) for d in docs}
        first_chunk_ids = self.store.first_chunk_ids()

        with self._lock:
            if self._title_index is None:
                self._title_index = title_index
                self._first_chunk_ids = first_chunk_ids
                self._title_meta = title_meta
            return self._title_index, self._first_chunk_ids, self._title_meta

    def _title_channel(self, query_tokens: list[str], source: str | None = None,
                       category: str | None = None) -> dict[str, float]:
        """标题精确匹配通道：标题覆盖查询词 ≥ title_cover 的文档，注入其首块。

        在注入 RRF 前即完成 source/category 过滤，避免越界文档污染排序与挤占预算。
        """
        if self.s.title_boost <= 1.0:
            return {}
        qset = {t for t in query_tokens if len(t) > 1}
        if not qset:
            return {}
        title_index, first_chunk_ids, title_meta = self._get_title_snapshot()
        if not first_chunk_ids:
            return {}
        out: dict[str, float] = {}
        for doc_id, ttoks in title_index.items():
            if not ttoks:
                continue
            if source or category:
                doc_src, doc_cat = title_meta.get(doc_id, ("", ""))
                if (source and doc_src != source) or (category and doc_cat != category):
                    continue
            cover = len(qset & ttoks) / len(qset)
            if cover >= self.s.title_cover:
                cid = first_chunk_ids.get(doc_id)
                if cid:
                    out[cid] = round(cover, 3)
        return out

    def _title_tokens(self, title: str) -> frozenset[str]:
        return _cached_title_tokens(title)

    def _title_boost(self, query_tokens: list[str], title: str) -> float:
        """标题亲和度（BM25F-lite 字段加权）：查询词对文档标题的覆盖率达标即加权。"""
        if self.s.title_boost <= 1.0 or not query_tokens:
            return 1.0
        qset = {t for t in query_tokens if len(t) > 1}
        if not qset:
            return 1.0
        cover = len(qset & _cached_title_tokens(title)) / len(qset)
        return self.s.title_boost if cover >= self.s.title_cover else 1.0

    def reload(self) -> None:
        """索引重建后调用：锁外构建新 BM25，再原子替换并失效全部标题通道缓存。"""
        new_bm25 = BM25Index(self.store.all_chunks())
        with self._lock:
            self.bm25 = new_bm25
            self._title_index = None
            self._first_chunk_ids = None
            self._title_meta = None
        _cached_title_tokens.cache_clear()

    def weight_for(self, source: str, path: str) -> float:
        """信噪比权重 L1+L2：来源权重 × 路径惩罚（首个命中 glob 生效）。"""
        w = max(0.0, float((self.s.source_weights or {}).get(source, 1.0)))
        norm_path = (path or "").replace("\\", "/")
        for pat, pen in self._path_penalties:
            if fnmatch.fnmatch(norm_path, pat):
                w *= max(0.0, pen)
                break
        return w

    def _weight_full(self, source: str, path: str, text: str) -> float:
        """三层权重：L1 来源 × L2 路径 × L3 语域（对话转录按 alpha 降权）。"""
        w = self.weight_for(source, path)
        if self.s.enable_register:
            factor = max(0.0, 1.0 - self.s.register_alpha * register_score(text))
            w *= factor
        return w

    def _mmr_select(self, weighted: list[tuple[str, float, float]],
                    rows: dict[str, ChunkRow], k: int) -> list[str]:
        """MMR（Carbonell & Goldstein 1998）：相关性 λ + 分散度 (1-λ)。

        相似度用块分词的 Jaccard（tokens 已缓存在 SQLite，零额外开销）。
        使用安全的非负归一化，防止全负分时除以负 max_score 导致排序反转。
        """
        lam = self.s.mmr_lambda
        if lam >= 1.0 or len(weighted) <= 1:
            return [cid for cid, _, _ in weighted]

        raw_scores = [s for _, s, _ in weighted]
        min_s = min(raw_scores)
        max_s = max(raw_scores)
        if max_s <= 0.0:
            span = (max_s - min_s) or 1.0
            norm_scores = {cid: (s - min_s) / span for cid, s, _ in weighted}
        else:
            norm_scores = {cid: max(s, 0.0) / max_s for cid, s, _ in weighted}

        toksets = {cid: set(rows[cid].tokens or []) for cid, _, _ in weighted}

        def jac(a: str, b: str) -> float:
            sa, sb = toksets.get(a, set()), toksets.get(b, set())
            if not sa or not sb:
                return 0.0
            inter = len(sa & sb)
            return inter / (len(sa) + len(sb) - inter)

        pool = list(weighted)
        selected: list[str] = []
        limit = max(k * 2, 8)
        while pool and len(selected) < limit:
            best_pos = 0
            best_val = -float("inf")
            for idx, (cid, _s, _w) in enumerate(pool):
                div = max((jac(cid, sel) for sel in selected), default=0.0)
                val = lam * norm_scores[cid] - (1.0 - lam) * div
                if val > best_val:
                    best_val = val
                    best_pos = idx
            selected.append(pool.pop(best_pos)[0])
        return selected

    def search(self, query: str, k: int | None = None, source: str | None = None,
               category: str | None = None, mode: str = "hybrid",
               query_vector: list[float] | None = None,
               trace_out: dict | None = None) -> list[SearchHit]:
        if mode not in _VALID_MODES:
            raise ValueError(f"不支持的检索模式: {mode!r}，必须是 hybrid / bm25 / vector")
        top_k = self.s.final_top_k if k is None else int(k)
        t0 = time.perf_counter()

        if top_k <= 0 or not query or not query.strip():
            if trace_out is not None:
                trace_out.update({
                    "bm25_candidates": 0, "vector_candidates": 0,
                    "fused": 0, "returned": 0,
                    "elapsed_ms": round((time.perf_counter() - t0) * 1000, 1),
                })
            return []

        source = source or None
        category = category or None
        with self._lock:
            bm25 = self.bm25

        qtokens_full = tokenize(query)
        channels: dict[str, dict[str, float]] = {}  # chunk_id -> {channel: 原始分}
        n_bm25 = n_vector = 0

        if mode in ("hybrid", "bm25"):
            # BM25 在取 Top-K 前即应用 source/category 过滤，避免召回预算被过滤掉的来源浪费
            bm_hits = bm25.search(query, self.s.retrieve_top_k, source=source, category=category)
            n_bm25 = len(bm_hits)
            for cid, score in bm_hits:
                if math.isfinite(score):
                    channels.setdefault(cid, {})["bm25"] = score

        if mode in ("hybrid", "vector"):
            qvec = query_vector if query_vector is not None else self.embedder.embed_query(query)
            vec_hits = self.vector.query(qvec, self.s.retrieve_top_k, source, category)
            n_vector = len(vec_hits)
            for cid, sim in vec_hits:
                if not math.isfinite(sim) or sim < self.s.vector_min_sim:
                    continue  # 低于门槛或异常 NaN/Inf 不参与融合
                channels.setdefault(cid, {})["vector"] = sim

        if mode == "hybrid":
            # 标题精确匹配通道（第三路）：同样前置 source/category 过滤
            for cid, cov in self._title_channel(qtokens_full, source=source, category=category).items():
                channels.setdefault(cid, {})["title"] = cov

        if not channels:
            if trace_out is not None:
                trace_out.update({
                    "bm25_candidates": n_bm25, "vector_candidates": n_vector,
                    "fused": 0, "returned": 0,
                    "elapsed_ms": round((time.perf_counter() - t0) * 1000, 1),
                })
            return []

        if mode == "hybrid":
            # RRF：score = Σ 1/(k + rank)，rank 从 1 起；只命中一路的结果天然靠后
            rrf: dict[str, float] = {}
            for channel in ("title", "bm25", "vector"):
                ranked = sorted(
                    ((cid, ch[channel]) for cid, ch in channels.items() if channel in ch),
                    key=lambda x: x[1], reverse=True,
                )
                for rank, (cid, _) in enumerate(ranked, 1):
                    rrf[cid] = rrf.get(cid, 0.0) + 1.0 / (self.s.rrf_k + rank)
            fused = sorted(rrf.items(), key=lambda x: x[1], reverse=True)
        else:  # 单路模式直接用原始分排序
            fused = sorted(
                ((cid, max(ch.values())) for cid, ch in channels.items()),
                key=lambda x: x[1], reverse=True,
            )

        # 三层信噪比加权 + 标题亲和度（在 MMR 前完成元数据过滤，防止 MMR 预算被过滤项耗尽）
        cand_ids = [cid for cid, _ in fused[: top_k * 8]]
        rows = self.store.chunk_by_ids(cand_ids)
        weighted: list[tuple[str, float, float]] = []
        for cid, score in fused[: top_k * 8]:
            row = rows.get(cid)
            if row is None:
                continue
            if (source and row.source != source) or (category and row.category != category):
                continue
            w = self._weight_full(row.source, row.path, row.text)
            w *= self._title_boost(qtokens_full, row.doc_title)
            final_s = score * w
            if math.isfinite(final_s):
                weighted.append((cid, final_s, w))
        weighted.sort(key=lambda x: x[1], reverse=True)
        weight_map = {cid: (s, w) for cid, s, w in weighted}

        # MMR 多样性：打散同篇相邻块与近重复转录
        selected = self._mmr_select(weighted, rows, top_k)

        hits: list[SearchHit] = []
        hit_cap = max(top_k * 3, 12)
        for cid in selected:
            score, w = weight_map[cid]
            row = rows[cid]
            hits.append(SearchHit(
                chunk_id=cid, doc_id=row.doc_id, doc_title=row.doc_title,
                source=row.source, category=row.category, url=row.url, path=row.path,
                text=row.text, score=round(score, 4), weight=round(w, 3),
                channels=sorted(channels[cid]), channel_scores=dict(channels[cid]),
            ))
            if len(hits) >= hit_cap:
                break

        if self.reranker and hits:
            t1 = time.perf_counter()
            head, tail = hits[: self.s.rerank_top_n], hits[self.s.rerank_top_n:]
            try:
                scores = self.reranker.rerank(query, [h.text for h in head])
                if len(scores) != len(head):
                    raise ValueError(f"reranker 返回分数条数不匹配: {len(scores)} != {len(head)}")
                for h, sc in zip(head, scores):
                    if not math.isfinite(sc):
                        continue
                    h.channel_scores["rerank"] = round(float(sc), 4)
                    # Sigmoid 归一化至 (0,1)，避免负 logit 与 tail 融合分尺度冲突
                    h.score = round(_sigmoid(sc), 4)
                    h.channels = h.channels + ["rerank"]
                hits = sorted(
                    head, key=lambda h: h.channel_scores.get("rerank", -float("inf")), reverse=True
                ) + tail
                log.debug("rerank %d candidates in %.0fms", len(head), (time.perf_counter() - t1) * 1000)
            except Exception as exc:
                # 优雅降级：重排异常不阻断主检索链路
                log.warning("reranker 推理失败，回退至融合排序: %s", exc)

        hits = hits[:top_k]

        # small-to-big：按真实 seq 定位命中块，避免 seq 空洞导致父窗口错位
        if self.s.parent_radius > 0:
            for h in hits:
                try:
                    seq = int(h.chunk_id.rsplit("::", 1)[1])
                except (IndexError, ValueError):
                    continue
                window_pairs = self.store.window_with_seq(h.doc_id, seq, self.s.parent_radius)
                if not window_pairs:
                    continue
                hit_idx = _locate_seq_index(window_pairs, seq)
                parts = [text for _, text in window_pairs]
                h.parent = _parent_window(
                    parts, seq, self.s.parent_radius, self.s.parent_max_chars, hit_idx=hit_idx
                )

        qtokens_snip = [t for t in qtokens_full if len(t) > 1] or [query.strip()]
        for h in hits:
            h.snippet = _snippet(h.text, qtokens_snip)

        elapsed = round((time.perf_counter() - t0) * 1000, 1)
        if trace_out is not None:
            top = hits[:top_k]
            trace_out.update({
                "bm25_candidates": n_bm25,
                "vector_candidates": n_vector,
                "fused": len(channels),
                "weighted": len(weighted),
                "mmr_lambda": self.s.mmr_lambda,
                "register": self.s.enable_register,
                "returned": len(hits),
                "noise_top": round(
                    sum(1 for h in top if h.weight < 0.8) / max(len(top), 1), 3
                ),
                "elapsed_ms": elapsed,
            })
        log.debug("search(%s) %d hits in %.0fms", mode, len(hits), (time.perf_counter() - t0) * 1000)
        return hits


def format_hits_console(hits: list[SearchHit]) -> str:
    lines = []
    for i, h in enumerate(hits, 1):
        lines.append(
            f"[{i}] ({h.score:.3f}) {h.doc_title}  〔{SOURCE_LABELS.get(h.source, h.source)} · {h.category}〕"
        )
        lines.append(f"    {h.snippet}")
        lines.append(f"    ↳ {h.url or h.path}   [{','.join(h.channels)}]")
    return "\n".join(lines)
