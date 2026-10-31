"""检索评测：golden set × {bm25, vector, hybrid, hybrid+rerank} → Recall@5 / MRR@10 / nDCG@5 / 延迟。"""
from __future__ import annotations

import json
import logging
import math
import time
from datetime import datetime
from pathlib import Path

log = logging.getLogger(__name__)

_MODES = [
    ("bm25", "BM25 关键词", False),
    ("vector", "向量检索", False),
    ("hybrid", "混合 RRF（无重排）", False),
    ("hybrid+", "混合 + 交叉编码器重排", True),
]


def _doc_rank(hits, expect_ids: set[str]) -> int:
    """期望文档在结果中的最佳名次（按 doc 去重），不在则 0。"""
    seen = set()
    for rank, h in enumerate(hits, 1):
        if h.doc_id in seen:
            continue
        seen.add(h.doc_id)
        if h.doc_id in expect_ids:
            return rank
    return 0


def _resolve_expect(c: dict, store) -> set[str]:
    """doubao 直接给 doc_id；其他来源按路径/标题子串解析出 doc_id。"""
    ids = set(c.get("expect_doc_ids", []))
    if c.get("expect_path_sub"):
        sub = c["expect_path_sub"].lower()
        ids |= {d["doc_id"] for d in store.all_docs() if sub in d["path"].lower()}
    if c.get("expect_title_sub"):
        sub = c["expect_title_sub"].lower()
        ids |= {d["doc_id"] for d in store.all_docs() if sub in d["title"].lower()}
    return ids


def _metrics(ranks: list[int], k: int) -> dict:
    n = len(ranks) or 1
    # 单相关文档下 Recall@k 等价于 Hit@k——用更准确的命名
    hit = sum(1 for r in ranks if 0 < r <= k) / n
    mrr = sum(1.0 / r for r in ranks if r) / n
    # nDCG@5：单相关文档下 = 1/log2(rank+1)，按题取均值
    ndcg = sum(1.0 / math.log2(r + 1) for r in ranks if 0 < r <= 5) / n
    return {"hit@5": round(hit, 3), "mrr@10": round(mrr, 3),
            "ndcg@5": round(ndcg, 3)}


def _noise_ratio(hits, limit: int = 5) -> float:
    """top-N 中被显著降权（weight<0.8）的结果占比——转写淹没策划知识的诊断指标。

    阈值 0.8：语域/路径的轻微标记（w≈0.95+）不算噪声，只统计实质性降权。
    """
    top = hits[:limit]
    if not top:
        return 0.0
    return sum(1 for h in top if h.weight < 0.8) / len(top)


def run_eval(golden_path: str | None = None, out_path: str | None = None, gate: bool = False):
    from .config import _find_project_root
    from .engine import Engine

    root = _find_project_root()  # 安装副本下 parents[N] 会指到 site-packages
    golden_file = Path(golden_path) if golden_path else root / "eval" / "golden_set.json"
    data = json.loads(golden_file.read_text(encoding="utf-8"))
    cases = data["cases"] if isinstance(data, dict) else data
    log.info("golden set: %d 题", len(cases))

    engine = Engine(with_reranker=True)
    if engine.reranker is None:
        # enable_rerank 默认已关（见报告结论），但评测必须真实测量重排行
        from .rerank import OnnxCrossEncoder

        try:
            engine.reranker = OnnxCrossEncoder(engine.s.rerank_model)
        except Exception as e:
            log.warning("重排器不可用，hybrid+ 行退化为 hybrid: %s", e)
    results = {}
    for mode, label, use_rerank in _MODES:
        engine.retriever.reranker = engine.reranker if use_rerank else None
        ranks, lat, noise = [], [], []
        for c in cases:
            t0 = time.perf_counter()
            hits = engine.search(c["question"], k=10, mode="hybrid" if mode.startswith("hybrid") else mode)
            lat.append((time.perf_counter() - t0) * 1000)
            ranks.append(_doc_rank(hits, _resolve_expect(c, engine.store)))
            noise.append(_noise_ratio(hits))
        lat.sort()
        results[mode] = {
            "label": label,
            **_metrics(ranks, k=5),
            "noise_top5": round(sum(noise) / len(noise), 3) if noise else 0.0,
            "p50_ms": round(lat[len(lat) // 2], 1),
            "p95_ms": round(lat[int(len(lat) * 0.95)], 1),
            "_ranks": ranks,
        }

    # 报告
    lines = [
        "# 检索评测报告",
        "",
        f"- 时间：{datetime.now().isoformat(timespec='seconds')}",
        f"- 数据集：`eval/golden_set.json`（{len(cases)} 题，人工标注目标文档）",
        "- 指标：Recall@5 / MRR@10 / nDCG@5（文档级，单相关文档）+ 端到端延迟",
        "- 噪声列：top-5 中被信噪比权重降权结果（聊天转写等）的平均占比，越低越好",
        "",
        "| 检索策略 | Hit@5 | MRR@10 | nDCG@5 | 噪声top5 | P50 延迟 | P95 延迟 |",
        "|---|---|---|---|---|---|---|",
    ]
    for mode, _, _ in _MODES:
        r = results[mode]
        lines.append(
            f"| {r['label']} | {r['hit@5']} | {r['mrr@10']} | {r['ndcg@5']} "
            f"| {r['noise_top5']} | {r['p50_ms']} ms | {r['p95_ms']} ms |"
        )
    base = results["bm25"]
    best = max(results.values(), key=lambda r: r["mrr@10"])
    lines += [
        "",
        f"**结论**：最优策略「{best['label']}」MRR@10={best['mrr@10']}，"
        f"对比纯 BM25（{base['mrr@10']}）"
        f"{'提升' if best['mrr@10'] >= base['mrr@10'] else '下降'} "
        f"{abs(best['mrr@10'] - base['mrr@10']):.3f}。",
        "",
        "## 各题命中名次（0=未进前 10）",
        "",
        "| 题目 | bm25 | vector | hybrid | hybrid+ |",
        "|---|---|---|---|---|",
    ]
    for i, c in enumerate(cases):
        cells = [str(results[m]["_ranks"][i]) for m, _, _ in _MODES]
        lines.append(f"| {c['question'][:40]} | " + " | ".join(cells) + " |")

    out = Path(out_path) if out_path else root / "eval" / "report.md"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    for m in results:
        results[m].pop("_ranks")
    # last_run 与 golden 一一对应：heldout 的结果绝不覆盖 dev 集的门禁基线
    if golden_file.stem == "golden_set":
        last_run = out.parent / "last_run.json"
    else:
        last_run = out.parent / f"last_run_{golden_file.stem}.json"

    # 质量门禁：只比较【默认策略 hybrid】的 MRR——取四策略最大值会掩盖默认策略的回退
    if gate and last_run.exists():
        try:
            prev = json.loads(last_run.read_text(encoding="utf-8"))["results"]
            prev_mrr = prev["hybrid"]["mrr@10"]
            cur_mrr = results["hybrid"]["mrr@10"]
            if cur_mrr < prev_mrr * 0.9:
                print(f"\n❌ 质量门禁未通过：默认策略 MRR@10 {prev_mrr} → {cur_mrr}（回退超 10%）\n报告: {out}")
                raise SystemExit(1)
            print(f"\n✅ 质量门禁通过：默认策略 MRR@10 {prev_mrr} → {cur_mrr}")
        except (KeyError, ValueError) as e:
            log.warning("门禁比对失败（last_run.json 可能是旧格式）: %s", e)

    (last_run).write_text(
        json.dumps({"results": results, "n_cases": len(cases)}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"\n{chr(10).join(lines[6:14])}")
    print(f"\n完整报告: {out}")
