"""导出轻量文档索引 JSON，供 VitePress 前端离线搜索 / 展示全库目录。"""
from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

from .config import _find_project_root, load_settings


def export_search_json(excerpt: int = 300, out_path: str | None = None) -> Path:
    """导出轻量文档索引。单趟内存归组取每篇前 5 块最长者，消除 N+1 SQLite 查询。"""
    from .store import Store

    s = load_settings()
    store = Store(s.db_path, read_only=True)
    docs_meta = store.all_docs()

    first_row: dict[str, object] = {}
    best_excerpt: dict[str, str] = {}
    seen_counts: dict[str, int] = {}

    for row in store.all_chunks():  # all_chunks 按 (doc_id, seq) 升序，一次遍历完成
        did = row.doc_id
        first_row.setdefault(did, row)
        cnt = seen_counts.get(did, 0)
        if cnt < 5:
            seen_counts[did] = cnt + 1
            prev = best_excerpt.get(did, "")
            if len(row.text) > len(prev):
                best_excerpt[did] = row.text

    docs = []
    for d in docs_meta:
        did = d["doc_id"]
        r = first_row.get(did)
        docs.append({
            "id": did,
            "source": r.source if r else d.get("source", ""),
            "title": d["title"],
            "category": r.category if r else d.get("category", ""),
            "url": r.url if r else "",
            "path": d["path"],
            "excerpt": best_excerpt.get(did, "")[:excerpt].replace("\n", " "),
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
