"""hybrid 未命中案例分析（外部审查建议：先分析未命中，再决定是否改融合算法）。

对 golden set 中 hybrid 排名 >5 或未命中的题目，逐题输出：
期望文档、实际 top-5（含来源/权重/分数），并按来源归类失败模式。

用法：python -m knowledge_engine.eval_misses  或独立运行本脚本。
输出：eval/miss_analysis.md
"""
from __future__ import annotations

import json
import logging
from collections import Counter
from datetime import datetime
from pathlib import Path

log = logging.getLogger(__name__)


def analyze_misses(golden_path: str | None = None, out_path: str | None = None,
                   rank_threshold: int = 5):
    from .config import _find_project_root
    from .engine import Engine

    root = _find_project_root()
    golden_file = Path(golden_path) if golden_path else root / "eval" / "golden_set.json"
    data = json.loads(golden_file.read_text(encoding="utf-8"))
    cases = data["cases"] if isinstance(data, dict) else data

    engine = Engine(with_reranker=False)

    def resolve(c):
        ids = set(c.get("expect_doc_ids", []))
        if c.get("expect_path_sub"):
            sub = c["expect_path_sub"].lower()
            ids |= {d["doc_id"] for d in engine.store.all_docs() if sub in d["path"].lower()}
        if c.get("expect_title_sub"):
            sub = c["expect_title_sub"].lower()
            ids |= {d["doc_id"] for d in engine.store.all_docs() if sub in d["title"].lower()}
        return ids

    lines = [
        "# hybrid 未命中案例分析",
        "",
        f"- 时间：{datetime.now().isoformat(timespec='seconds')}",
        f"- 判定：期望文档排名 >{rank_threshold} 或未进 top-10 记为未命中",
        "",
    ]
    miss_cases = []
    for c in cases:
        hits = engine.search(c["question"], k=10, mode="hybrid")
        expect = resolve(c)
        rank = 0
        seen = set()
        for i, h in enumerate(hits, 1):
            if h.doc_id in seen:
                continue
            seen.add(h.doc_id)
            if h.doc_id in expect:
                rank = i
                break
        if 0 < rank <= rank_threshold:
            continue
        miss_cases.append((c, rank, hits))

    fail_sources = Counter()
    for c, rank, hits in miss_cases:
        lines.append(f"## [{c['qid']}] {c['question']}")
        lines.append(f"- 标签：`{c.get('tag', '')}`  期望：`{c.get('expect_doc_ids') or c.get('expect_path_sub') or c.get('expect_title_sub')}`  实际名次：**{rank or '未进 top-10'}**")
        lines.append("- 实际 top-5：")
        for i, h in enumerate(hits[:5], 1):
            lines.append(f"  {i}. ({h.score:.3f}, w={h.weight}) {h.doc_title[:46]} [{h.source}] {h.url[:60] if h.url else ''}")
        if hits:
            fail_sources[hits[0].source] += 1
        lines.append("")

    lines.insert(4, f"- 未命中 **{len(miss_cases)}/{len(cases)}** 题；未命中题的 top-1 来源分布：{dict(fail_sources)}")
    out = Path(out_path) if out_path else root / "eval" / "miss_analysis.md"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"未命中 {len(miss_cases)}/{len(cases)} 题；报告: {out}")
    return miss_cases


if __name__ == "__main__":
    logging.basicConfig(level=logging.WARNING)
    analyze_misses()
