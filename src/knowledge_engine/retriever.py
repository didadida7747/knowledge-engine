"""混合检索：BM25 + 向量双路召回 → RRF 融合 → 信噪比加权 → 可选重排 → 引用拼装。"""
from __future__ import annotations

import fnmatch
import logging
import time

from .config import Settings
from .schemas import SOURCE_LABELS, SearchHit
from .store import Store

log = logging.getLogger(__name__)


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


def _parent_window(parts: list[str], seq: int, radius: int, max_chars: int) -> str:
    """以命中块为中心的窗口：命中块完整保留，剩余预算向两侧扩展（先左后右）。"""
    hit_idx = min(seq, radius)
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


class HybridRetriever:
    def __init__(self, settings: Settings, store: Store, vector_store, embedder, bm25_index, reranker=None):
        self.s = settings
        self.store = store
        self.vector = vector_store
        self.embedder = embedder
        self.bm25 = bm25_index
        self.reranker = reranker
        self._path_penalties = [
            (pat, float(w)) for pat, w in (settings.path_penalties or [])
        ]
        self._title_tokens_cache: dict[str, set[str]] = {}
        self._title_index: dict[str, set[str]] | None = None   # doc_id → 标题词集合
        self._first_chunk_ids: dict[str, str] | None = None    # doc_id → 首块 id

    def _ensure_title_index(self):
        """标题通道的倒排原料：全库标题词集合 + 首块映射（懒加载，千级文档秒级）。"""
        if self._title_index is None:
            docs = self.store.all_docs()
            self._title_index = {d["doc_id"]: self._title_tokens(d["title"]) for d in docs}
            self._first_chunk_ids = self.store.first_chunk_ids()

    def _title_channel(self, query_tokens: list[str]) -> dict[str, float]:
        """标题精确匹配通道：标题覆盖查询词 ≥ title_cover 的文档，注入其首块。

        解决"产出知识文档的调研会话转录 tf 碾压文档本身"——按标题找文档时，
        标题命中率是 tf 无法竞争的硬信号。受 title_boost 总开关门控（=1.0 全关）。
        """
        if self.s.title_boost <= 1.0:
            return {}
        self._ensure_title_index()
        qset = {t for t in query_tokens if len(t) > 1}
        if not qset or not self._first_chunk_ids:
            return {}
        out: dict[str, float] = {}
        for doc_id, ttoks in self._title_index.items():
            if not ttoks:
                continue
            cover = len(qset & ttoks) / len(qset)
            if cover >= self.s.title_cover:
                cid = self._first_chunk_ids.get(doc_id)
                if cid:
                    out[cid] = round(cover, 3)
        return out

    def _title_tokens(self, title: str) -> set[str]:
        from .bm25 import tokenize

        cached = self._title_tokens_cache.get(title)
        if cached is None:
            cached = {t for t in tokenize(title) if len(t) > 1}
            self._title_tokens_cache[title] = cached
        return cached

    def _title_boost(self, query_tokens: list[str], title: str) -> float:
        """标题亲和度（BM25F-lite 字段加权）：查询词对文档标题的覆盖率达标即加权。

        场景：产出知识文档的调研会话转录，任务语句在块内反复出现，BM25 tf 碾压
        知识文档本身——但转录的标题是会话文件名，标题覆盖率为 0。覆盖率达标
        （默认 ≥0.8）说明"用户在按标题找这篇文档"，是用户可解释的强信号。
        """
        if self.s.title_boost <= 1.0 or not query_tokens:
            return 1.0
        qset = {t for t in query_tokens if len(t) > 1}
        if not qset:
            return 1.0
        cover = len(qset & self._title_tokens(title)) / len(qset)
        return self.s.title_boost if cover >= self.s.title_cover else 1.0

    def reload(self):
        """索引重建后调用：从 store 重读 chunks 重建 BM25。"""
        from .bm25 import BM25Index

        self.bm25 = BM25Index(self.store.all_chunks())

    def weight_for(self, source: str, path: str) -> float:
        """信噪比权重 L1+L2：来源权重 × 路径惩罚（首个命中 glob 生效）。"""
        w = (self.s.source_weights or {}).get(source, 1.0)
        norm_path = (path or "").replace("\\", "/")
        for pat, pen in self._path_penalties:
            if fnmatch.fnmatch(norm_path, pat):
                w *= pen
                break
        return w

    def _weight_full(self, source: str, path: str, text: str) -> float:
        """三层权重：L1 来源 × L2 路径 × L3 语域（对话转录按 alpha 降权）。"""
        w = self.weight_for(source, path)
        if self.s.enable_register:
            from .quality import register_score

            w *= 1.0 - self.s.register_alpha * register_score(text)
        return w

    def _mmr_select(self, weighted: list[tuple[str, float, float]], rows: dict, k: int) -> list[str]:
        """MMR（Carbonell & Goldstein 1998）：相关性 λ + 分散度 (1-λ)。

        相似度用块分词的 Jaccard（tokens 已缓存在 SQLite，零额外开销）。
        同时抑制两类拥挤：同一篇的相邻块、转写近重复段。
        """
        lam = self.s.mmr_lambda
        if lam >= 1.0 or len(weighted) <= 1:
            return [cid for cid, _, _ in weighted]
        max_score = max(s for _, s, _ in weighted) or 1.0
        toksets = {cid: set(rows[cid].tokens or []) for cid, _, _ in weighted}

        def jac(a: str, b: str) -> float:
            sa, sb = toksets.get(a, set()), toksets.get(b, set())
            if not sa or not sb:
                return 0.0
            inter = len(sa & sb)
            return inter / (len(sa) + len(sb) - inter)

        pool = list(weighted)
        selected: list[str] = []
        while pool and len(selected) < max(k * 2, 8):
            def mmr(item):
                cid, s, _ = item
                div = max((jac(cid, sel) for sel in selected), default=0.0)
                return lam * (s / max_score) - (1 - lam) * div

            pool.sort(key=mmr, reverse=True)
            selected.append(pool.pop(0)[0])
        return selected

    def search(self, query: str, k: int | None = None, source: str | None = None,
               category: str | None = None, mode: str = "hybrid",
               query_vector: list[float] | None = None,
               trace_out: dict | None = None) -> list[SearchHit]:
        k = k or self.s.final_top_k
        t0 = time.perf_counter()
        trace: dict = {}
        channels: dict[str, dict[str, float]] = {}  # chunk_id -> {channel: 原始分}
        n_bm25 = n_vector = 0

        if mode in ("hybrid", "bm25"):
            bm_hits = self.bm25.search(query, self.s.retrieve_top_k)
            n_bm25 = len(bm_hits)
            if source or category:
                # BM25 无元数据过滤能力，召回预算别浪费在会被丢弃的来源上
                rows0 = self.store.chunk_by_ids([cid for cid, _ in bm_hits])
                bm_hits = [
                    (cid, s) for cid, s in bm_hits
                    if (r := rows0.get(cid)) is not None
                    and (not source or r.source == source)
                    and (not category or r.category == category)
                ]
            for cid, score in bm_hits:
                channels.setdefault(cid, {})["bm25"] = score
        if mode in ("hybrid", "vector"):
            qvec = query_vector if query_vector is not None else self.embedder.embed_query(query)
            vec_hits = self.vector.query(qvec, self.s.retrieve_top_k, source, category)
            n_vector = len(vec_hits)
            for cid, sim in vec_hits:
                if sim < self.s.vector_min_sim:
                    continue  # 低于门槛的弱相似不参与融合，防纯虚词重叠噪声
                channels.setdefault(cid, {})["vector"] = sim

        if not channels:
            if trace_out is not None:
                trace_out.update({"bm25_candidates": n_bm25, "vector_candidates": n_vector,
                                  "fused": 0, "returned": 0,
                                  "elapsed_ms": round((time.perf_counter() - t0) * 1000, 1)})
            return []

        from .bm25 import tokenize as _tokenize

        if mode == "hybrid":
            # 标题精确匹配通道（第三路）：按标题找文档时，标题命中率是 tf 无法
            # 竞争的硬信号；注入融合阶段与 bm25/vector 同台 RRF
            for cid, cov in self._title_channel(_tokenize(query)).items():
                channels.setdefault(cid, {})["title"] = cov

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

        # 三层信噪比加权 + 标题亲和度，然后重排：策划知识 > 过程性转录
        from .bm25 import tokenize as _tokenize

        qtokens_full = _tokenize(query)
        rows = self.store.chunk_by_ids([cid for cid, _ in fused[: k * 8]])
        weighted: list[tuple[str, float, float]] = []
        for cid, score in fused[: k * 8]:
            row = rows.get(cid)
            if row is None:
                continue
            w = self._weight_full(row.source, row.path, row.text)
            w *= self._title_boost(qtokens_full, row.doc_title)
            weighted.append((cid, score * w, w))
        weighted.sort(key=lambda x: x[1], reverse=True)

        # MMR 多样性：打散同篇相邻块与近重复转录
        selected = self._mmr_select(weighted, rows, k)

        hits: list[SearchHit] = []
        for cid in selected:
            score, w = next((s, ww) for c, s, ww in weighted if c == cid)
            row = rows[cid]
            if (source and row.source != source) or (category and row.category != category):
                continue
            hits.append(SearchHit(
                chunk_id=cid, doc_id=row.doc_id, doc_title=row.doc_title,
                source=row.source, category=row.category, url=row.url, path=row.path,
                text=row.text, score=round(score, 4), weight=round(w, 3),
                channels=sorted(channels[cid]), channel_scores=dict(channels[cid]),
            ))
            if len(hits) >= max(k * 3, 12):
                break

        if self.reranker and hits:
            t1 = time.perf_counter()
            # 只精排融合后前 N 条（rerank_top_n），其余保持融合序——
            # 24 候选 × 512 token 曾贡献重排 P50 的大头
            head, tail = hits[: self.s.rerank_top_n], hits[self.s.rerank_top_n:]
            scores = self.reranker.rerank(query, [h.text for h in head])
            for h, sc in zip(head, scores):
                h.score = round(sc, 4)
                h.channels = h.channels + ["rerank"]
            hits = sorted(head, key=lambda h: h.score, reverse=True) + tail
            log.debug("rerank %d candidates in %.0fms", len(head), (time.perf_counter() - t1) * 1000)

        hits = hits[:k]
        # small-to-big（借鉴 LlamaIndex parent-document）：检索匹配小块，
        # 命中后取同文档相邻块拼出 parent 窗口，供问答上下文与原文预览。
        # 命中块必须完整保留，预算按"命中块居中、向两侧扩展"分配。
        if self.s.parent_radius > 0:
            for h in hits:
                try:
                    seq = int(h.chunk_id.rsplit("::", 1)[1])
                except (IndexError, ValueError):
                    continue
                parts = self.store.window(h.doc_id, seq, self.s.parent_radius)
                if not parts:
                    continue
                h.parent = _parent_window(parts, seq, self.s.parent_radius,
                                          self.s.parent_max_chars)

        from .bm25 import tokenize

        qtokens = [t for t in tokenize(query) if len(t) > 1] or [query]
        for h in hits:
            h.snippet = _snippet(h.text, qtokens)
        elapsed = round((time.perf_counter() - t0) * 1000, 1)
        if trace_out is not None:
            top = hits[:k]
            trace_out.update({
                "bm25_candidates": n_bm25,
                "vector_candidates": n_vector,
                "fused": len(channels),
                "weighted": len(weighted),
                "mmr_lambda": self.s.mmr_lambda,
                "register": self.s.enable_register,
                "returned": len(hits),
                "noise_top": round(
                    sum(1 for h in top if h.weight < 0.8) / max(len(top), 1), 3),  # <0.8 才算显著降权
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
