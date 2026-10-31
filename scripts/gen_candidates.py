"""生成 held-out 扩容候选集（确定性抽样，标题派生，**需人工改写与复核**）。

外部审查建议把 held-out 扩到 60-100 题。本脚本从索引确定性抽样（seed 固定），
按模板把文档标题转成候选问题写入 eval/golden_set_candidates.json。
标题派生题偏关键词风格——人工复核时请：①改写为口语/语义问法 ②剔除歧义题 ③补充同族文档。

用法：python scripts/gen_candidates.py --n 60
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from knowledge_engine.config import load_settings  # noqa: E402
from knowledge_engine.store import Store  # noqa: E402

TEMPLATES = [
    "有没有关于「{t}」的资料？",
    "「{t}」相关的文档放在哪里？",
    "帮我找一下 {t} 方面的内容",
]

_NUM_PREFIX = re.compile(r"^\s*\d+(\.\d+)*\s*[·•\-_]?\s*")


def title_to_topic(title: str) -> str:
    t = _NUM_PREFIX.sub("", title or "").strip()
    return (t or title or "").strip()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=60)
    ap.add_argument("--out", default="eval/golden_set_candidates.json")
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()

    s = load_settings()
    docs = [d for d in Store(s.db_path).all_docs() if d["title"]]
    # 分层抽样：doubao 为主（doc_id 稳定），四源都覆盖
    by_source: dict[str, list[dict]] = {}
    for d in sorted(docs, key=lambda x: x["doc_id"]):
        by_source.setdefault(d["source"], []).append(d)

    quota = {"doubao": 40, "obsidian": 10, "resources": 5, "internship": 5}
    picked: list[dict] = []
    i = 0
    while len(picked) < args.n:
        progressed = False
        for src, items in sorted(by_source.items()):
            q = quota.get(src, 3)
            have = sum(1 for p in picked if p["source"] == src)
            if have < q and i < len(items):
                picked.append(items[i])
                progressed = True
        if not progressed:
            break
        i += 1

    cases = []
    for idx, d in enumerate(picked, 1):
        topic = title_to_topic(d["title"])
        if len(topic) < 3:
            continue
        q = TEMPLATES[idx % len(TEMPLATES)].format(t=topic)
        cases.append({
            "qid": f"c{idx:02d}",
            "question": q,
            "expect_doc_ids": [d["doc_id"]],
            "source_hint": d["source"],
            "title_hint": d["title"],
            "tag": "candidates/标题派生-待人工改写复核",
        })

    out = Path(args.out)
    payload = {
        "_说明": "held-out 扩容候选：确定性抽样 + 标题派生模板，仅是候选——人工改写问法、"
                "剔除歧义、补同族文档后，移入 golden_set_heldout.json 才计入指标。",
        "cases": cases,
    }
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"候选 {len(cases)} 题已写入 {out}（按来源："
          f"{ {k: sum(1 for c in cases if c['source_hint']==k) for k in by_source} }）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
