"""用 LLM 从真实语料自动扩容检索评测集（可选工具）。

需要配置 KE_OPENAI_BASE_URL / KE_OPENAI_API_KEY / KE_QA_MODEL。
从 store 抽样文档，让模型针对每篇正文生成一个自然的用户问题，
输出与 golden_set.json 同格式的评测文件（doubao 用稳定 doc_id 直标）。

用法：
    python scripts/gen_questions.py --n 30 --out eval/golden_set_auto.json
"""
from __future__ import annotations

import argparse
import json
import random
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from knowledge_engine.config import load_settings  # noqa: E402
from knowledge_engine.store import Store  # noqa: E402

PROMPT = """你是检索评测集的标注员。下面是一篇个人知识库文档的片段：

《{title}》（分类：{category}）
{excerpt}

请站在"用户想查资料"的角度，针对这篇文档写 1 个自然的中文问题：
- 优先写成口语/语义化问法，不要照抄标题里的关键词组合
- 答案必须能从上面的片段中找到
只输出 JSON：{{"question": "..."}}"""


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=30)
    ap.add_argument("--out", default="eval/golden_set_auto.json")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    s = load_settings()
    if not (s.openai_base_url and s.openai_api_key and s.qa_model):
        print("需要配置 KE_OPENAI_BASE_URL / KE_OPENAI_API_KEY / KE_QA_MODEL")
        return 1
    import httpx

    store = Store(s.db_path)
    rows = [
        d for d in store.all_docs()
        if re.fullmatch(r"d\d{3}", d["doc_id"])  # doubao 有稳定 doc_id，便于自动标注
    ]
    random.seed(args.seed)
    sample = random.sample(rows, min(args.n, len(rows)))
    print(f"抽样 {len(sample)} 篇（候选 {len(rows)} 篇 doubao 文档）")

    cases = []
    client = httpx.Client(base_url=s.openai_base_url.rstrip("/"), timeout=90)
    for i, d in enumerate(sample, 1):
        excerpt = _first_chunk_text(store, d["doc_id"], 1200)
        try:
            resp = client.post(
                "/chat/completions",
                headers={"Authorization": f"Bearer {s.openai_api_key}"},
                json={
                    "model": s.qa_model, "temperature": 0.6,
                    "messages": [{"role": "user", "content": PROMPT.format(
                        title=d["title"], category="见片段", excerpt=excerpt)}],
                },
            )
            resp.raise_for_status()
            text = resp.json()["choices"][0]["message"]["content"]
            m = re.search(r"\{.*?\}", text, re.S)
            q = json.loads(m.group(0))["question"].strip()
        except Exception as e:
            print(f"  [{i}/{len(sample)}] {d['doc_id']} 生成失败: {e}")
            continue
        cases.append({"qid": f"a{i:02d}", "question": q,
                      "expect_doc_ids": [d["doc_id"]], "tag": "auto/llm"})
        print(f"  [{i}/{len(sample)}] {d['doc_id']}  {q[:44]}")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"_说明": "LLM 自动生成，doubao doc_id 直标", "cases": cases},
                              ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"完成：{len(cases)} 题已写入 {out}")
    return 0


def _first_chunk_text(store: Store, doc_id: str, limit: int) -> str:
    for r in store.all_chunks():
        if r.doc_id == doc_id:
            return r.text[:limit]
    return ""


if __name__ == "__main__":
    raise SystemExit(main())
