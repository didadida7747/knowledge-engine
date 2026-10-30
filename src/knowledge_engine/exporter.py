"""导出轻量文档索引 JSON，供 VitePress 前端离线搜索 / 展示全库目录。"""
from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

from .config import _find_project_root, load_settings


def export_search_json(excerpt: int = 300, out_path: str | None = None) -> Path:
    """导出轻量文档索引。摘录取每篇前 5 块中最长的（首块常是元信息头）。"""
    from .store import Store

    s = load_settings()
    store = Store(s.db_path)
    docs_meta = store.all_docs()
    by_doc: dict[str, object] = {}
    for row in store.all_chunks():  # 一次遍历建 doc_id → 首个块行 索引
        by_doc.setdefault(row.doc_id, row)
    docs = []
    for d in docs_meta:
        r = by_doc.get(d["doc_id"])
        docs.append({
            "id": d["doc_id"], "source": r.source if r else "",
            "title": d["title"], "category": r.category if r else "",
            "url": r.url if r else "", "path": d["path"],
            "excerpt": store.seed_text(d["doc_id"], limit=excerpt).replace("\n", " "),
        })
    docs.sort(key=lambda x: (x["source"], x["category"], x["title"]))
    payload = {
        "generatedAt": datetime.now().isoformat(timespec="seconds"),
        "totalDocs": len(docs),
        "docs": docs,
    }
    root = _find_project_root()  # 不能用 parents[N]：安装副本在 site-packages 下层级不同
    out = Path(out_path) if out_path else root / "public" / "knowledge-index.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    return out
