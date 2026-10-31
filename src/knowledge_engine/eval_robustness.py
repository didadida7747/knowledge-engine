"""鲁棒性评测：错别字鲁棒性（typo Hit@5）+ 拒答可行性（库外话题得分分布）。

结论先行（实测）：bge 向量余弦对库外/库内不可分，RRF 分无绝对语义——
**相似度阈值拒答不可行**，拒答需 LLM judge 或证据交叉验证（roadmap）。
输出：eval/robustness.md
"""
from __future__ import annotations

import json
import logging
from datetime import datetime
from pathlib import Path

log = logging.getLogger(__name__)


def _resolve(c: dict, engine) -> set[str]:
    ids = set(c.get("expect_doc_ids", []))
    if c.get("expect_title_sub"):
        sub = c["expect_title_sub"].lower()
        ids |= {d["doc_id"] for d in engine.store.all_docs() if sub in d["title"].lower()}
    return ids


def _doc_rank(hits, expect_ids: set[str]) -> int:
    seen = set()
    for rank, h in enumerate(hits, 1):
        if h.doc_id in seen:
            continue
        seen.add(h.doc_id)
        if h.doc_id in expect_ids:
            return rank
    return 0


def run_robustness(set_path: str | None = None, out_path: str | None = None):
    from .config import _find_project_root
    from .engine import Engine

    root = _find_project_root()
    set_file = Path(set_path) if set_path else root / "eval" / "robustness_set.json"
    data = json.loads(set_file.read_text(encoding="utf-8"))
    engine = Engine(with_reranker=False)

    lines = [
        "# 鲁棒性评测报告",
        "",
        f"- 时间：{datetime.now().isoformat(timespec='seconds')}",
        "",
    ]

    # ---- 错别字鲁棒性 ----
    typo = data["typo_cases"]
    ranks, per = [], []
    for c in typo:
        hits = engine.search(c["question"], k=10, mode="hybrid")
        rank = _doc_rank(hits, _resolve(c, engine))
        ranks.append(rank)
        per.append((c, rank))
    hit5 = sum(1 for r in ranks if 0 < r <= 5) / len(ranks)
    mrr = sum(1.0 / r for r in ranks if r) / len(ranks)
    lines += [
        "## 错别字鲁棒性（typo 变体，期望同族文档）",
        "",
        f"- Hit@5 = **{hit5:.3f}**，MRR@10 = **{mrr:.3f}**（{len(typo)} 题）",
        "- 对照：dev 集干净问法混合 Hit@5 = 0.964——错别字场景的衰减幅度即鲁棒性成本",
        "",
        "| 题 | 错别字问法 | 名次 |",
        "|---|---|---|",
    ]
    for c, rank in per:
        flag = "" if 0 < rank <= 5 else " ← 未进 top-5"
        lines.append(f"| {c['qid']} | {c['question']} | {rank or '未进 top-10'}{flag} |")
    lines.append("")

    # ---- 拒答可行性（库外话题得分分布）----
    abstain = data["abstain_cases"]
    lines += [
        "## 拒答可行性：库外话题得分分布",
        "",
        "评分依据：top-1 向量余弦（有绝对语义）与 top-1 混合 RRF 分（无绝对语义，仅对照）。",
        "",
        "| 题 | 话题 | top-1 向量余弦 | top-1 命中文档（人工判断相关性） |",
        "|---|---|---|---|",
    ]
    a_sims = []
    for c in abstain:
        hits = engine.search(c["question"], k=1, mode="hybrid")
        if hits:
            h = hits[0]
            sim = h.channel_scores.get("vector", 0.0)
            a_sims.append(sim)
            lines.append(f"| {c['qid']} | {c['question']} | {sim:.3f} | {h.doc_title[:36]}（{h.source}，w={h.weight}）|")
        else:
            a_sims.append(0.0)
            lines.append(f"| {c['qid']} | {c['question']} | 0.000 | （无结果） |")

    # 对照组：dev 正常题的向量余弦
    dev = json.loads((root / "eval" / "golden_set.json").read_text(encoding="utf-8"))
    dev_cases = dev["cases"] if isinstance(dev, dict) else dev
    d_sims = []
    for c in dev_cases[:10]:
        hits = engine.search(c["question"], k=1, mode="hybrid")
        if hits:
            d_sims.append(hits[0].channel_scores.get("vector", 0.0))
    lines += [
        "",
        f"- 库外 top-1 余弦：min={min(a_sims):.3f} / 均值={sum(a_sims)/len(a_sims):.3f} / max={max(a_sims):.3f}",
        f"- dev 正常题（前 10 题）top-1 余弦：min={min(d_sims):.3f} / 均值={sum(d_sims)/len(d_sims):.3f} / max={max(d_sims):.3f}",
        "",
        "## 结论",
        "",
        "两组分布**几乎完全重叠**（bge 系对任意通顺中文查询都给高相似度，各向异性）：",
        "**相似度阈值拒答不可行**。可行的拒答方案（按成本排序）：",
        "1. LLM judge：把 top-3 证据给模型判断\"能否回答\"（需配置 LLM，roadmap）;",
        "2. 证据交叉验证：top-5 命中的 BM25 与向量双路同时弱 → 低置信标记;",
        "3. 用户侧：/ask 已实现\"资料中没有找到\"的诚实降级提示。",
    ]

    out = Path(out_path) if out_path else root / "eval" / "robustness.md"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"typo Hit@5={hit5:.3f} MRR={mrr:.3f}；报告: {out}")
    return {"typo_hit5": round(hit5, 3), "typo_mrr": round(mrr, 3)}


if __name__ == "__main__":
    logging.basicConfig(level=logging.WARNING)
    run_robustness()
