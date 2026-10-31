"""SQLite 持久层：docs / chunks / meta。

chunks 里冗余文档元数据并缓存 jieba 分词结果，服务启动时
BM25 直接从 tokens 列建索引，不用重新分词。
"""
from __future__ import annotations

import json
import sqlite3
import threading
from contextlib import contextmanager
from dataclasses import dataclass

from .schemas import DocRecord

_SCHEMA = """
CREATE TABLE IF NOT EXISTS docs(
  doc_id TEXT PRIMARY KEY,
  source TEXT NOT NULL,
  title TEXT,
  category TEXT,
  path TEXT,
  url TEXT,
  updated_at TEXT,
  content_hash TEXT,
  n_chunks INTEGER DEFAULT 0
);
CREATE INDEX IF NOT EXISTS idx_docs_source ON docs(source);
CREATE TABLE IF NOT EXISTS chunks(
  chunk_id TEXT PRIMARY KEY,
  doc_id TEXT NOT NULL,
  seq INTEGER NOT NULL,
  text TEXT NOT NULL,
  tokens TEXT NOT NULL DEFAULT '[]',
  doc_title TEXT, source TEXT, category TEXT, path TEXT, url TEXT
);
CREATE INDEX IF NOT EXISTS idx_chunks_doc ON chunks(doc_id);
CREATE TABLE IF NOT EXISTS meta(key TEXT PRIMARY KEY, value TEXT);
"""

_CHUNK_COLS = "chunk_id, doc_id, seq, text, tokens, doc_title, source, category, path, url"


@dataclass
class ChunkRow:
    chunk_id: str
    doc_id: str
    seq: int
    text: str
    tokens: list[str]
    doc_title: str
    source: str
    category: str
    path: str
    url: str


def _row_to_chunk(r: sqlite3.Row) -> ChunkRow:
    return ChunkRow(
        r["chunk_id"], r["doc_id"], r["seq"], r["text"], json.loads(r["tokens"]),
        r["doc_title"] or "", r["source"] or "", r["category"] or "",
        r["path"] or "", r["url"] or "",
    )


class Store:
    def __init__(self, db_path):
        self.db_path = str(db_path)
        self._lock = threading.Lock()
        with self._tx() as conn:
            conn.executescript(_SCHEMA)
            # 轻量迁移：旧库补 meta_hash 列（元数据变更检测）
            cols = {r[1] for r in conn.execute("PRAGMA table_info(docs)")}
            if "meta_hash" not in cols:
                conn.execute("ALTER TABLE docs ADD COLUMN meta_hash TEXT")

    @contextmanager
    def _tx(self):
        conn = sqlite3.connect(self.db_path, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        try:
            with conn:  # 自动提交事务
                yield conn
        finally:
            conn.close()

    @contextmanager
    def _read(self):
        conn = sqlite3.connect(f"file:{self.db_path}?mode=ro", uri=True, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        try:
            yield conn
        finally:
            conn.close()

    # ---- meta ----
    def get_meta(self, key: str, default: str = "") -> str:
        with self._read() as conn:
            row = conn.execute("SELECT value FROM meta WHERE key=?", (key,)).fetchone()
        return row["value"] if row else default

    def set_meta(self, key: str, value: str):
        with self._lock, self._tx() as conn:
            conn.execute(
                "INSERT INTO meta(key,value) VALUES(?,?) "
                "ON CONFLICT(key) DO UPDATE SET value=excluded.value",
                (key, str(value)),
            )

    # ---- docs ----
    def all_doc_hashes(self) -> dict[str, str]:
        with self._read() as conn:
            rows = conn.execute("SELECT doc_id, content_hash FROM docs").fetchall()
        return {r["doc_id"]: r["content_hash"] for r in rows}

    def all_doc_meta_hashes(self) -> dict[str, str]:
        with self._read() as conn:
            rows = conn.execute("SELECT doc_id, meta_hash FROM docs").fetchall()
        return {r["doc_id"]: (r["meta_hash"] or "") for r in rows}

    def update_doc_meta(self, doc: DocRecord, meta_hash: str):
        """仅元数据变更：更新 docs 行与 chunks 冗余列，不触碰向量。"""
        with self._lock, self._tx() as conn:
            conn.execute(
                "UPDATE docs SET title=?, category=?, path=?, url=?, updated_at=?, meta_hash=? "
                "WHERE doc_id=?",
                (doc.title, doc.category, doc.path, doc.url, doc.updated_at, meta_hash,
                 doc.doc_id),
            )
            conn.execute(
                "UPDATE chunks SET doc_title=?, category=?, path=?, url=? WHERE doc_id=?",
                (doc.title, doc.category, doc.path, doc.url, doc.doc_id),
            )

    def all_docs(self) -> list[dict]:
        with self._read() as conn:
            rows = conn.execute("SELECT doc_id, source, path, title FROM docs").fetchall()
        return [{"doc_id": r["doc_id"], "source": r["source"] or "",
                 "path": r["path"] or "", "title": r["title"] or ""}
                for r in rows]

    def doc_ids(self) -> list[str]:
        with self._read() as conn:
            return [r["doc_id"] for r in conn.execute("SELECT doc_id FROM docs")]

    def doc_count(self, source: str | None = None) -> int:
        with self._read() as conn:
            if source:
                return conn.execute(
                    "SELECT COUNT(*) c FROM docs WHERE source=?", (source,)
                ).fetchone()["c"]
            return conn.execute("SELECT COUNT(*) c FROM docs").fetchone()["c"]

    # ---- chunks ----
    def all_chunks(self) -> list[ChunkRow]:
        with self._read() as conn:
            rows = conn.execute(
                f"SELECT {_CHUNK_COLS} FROM chunks ORDER BY doc_id, seq"
            ).fetchall()
        return [_row_to_chunk(r) for r in rows]

    def chunk_by_ids(self, ids: list[str]) -> dict[str, ChunkRow]:
        if not ids:
            return {}
        out: dict[str, ChunkRow] = {}
        with self._read() as conn:
            for i in range(0, len(ids), 500):
                part = ids[i:i + 500]
                qs = ",".join("?" * len(part))
                rows = conn.execute(
                    f"SELECT {_CHUNK_COLS} FROM chunks WHERE chunk_id IN ({qs})", part
                ).fetchall()
                for r in rows:
                    out[r["chunk_id"]] = _row_to_chunk(r)
        return out

    def window(self, doc_id: str, seq: int, radius: int = 1) -> list[str]:
        """同一文档内 [seq-radius, seq+radius] 的块文本，按序返回（small-to-big 扩展用）。"""
        with self._read() as conn:
            rows = conn.execute(
                "SELECT text FROM chunks WHERE doc_id=? AND seq BETWEEN ? AND ? ORDER BY seq",
                (doc_id, seq - radius, seq + radius),
            ).fetchall()
        return [r["text"] for r in rows]

    def first_chunk_text(self, doc_id: str, limit: int = 1200) -> str:
        with self._read() as conn:
            r = conn.execute(
                "SELECT text FROM chunks WHERE doc_id=? ORDER BY seq LIMIT 1", (doc_id,)
            ).fetchone()
        return (r["text"] if r else "")[:limit]

    def first_chunk_ids(self) -> dict[str, str]:
        """每个文档的首块 chunk_id（seq=0），标题通道注入候选池用。"""
        with self._read() as conn:
            rows = conn.execute("SELECT doc_id, chunk_id FROM chunks WHERE seq=0").fetchall()
        return {r["doc_id"]: r["chunk_id"] for r in rows}

    def seed_text(self, doc_id: str, limit: int = 1200) -> str:
        """文档的向量代表块：前 5 块中最长的（首块常是元信息头，主题信号弱）。"""
        with self._read() as conn:
            rows = conn.execute(
                "SELECT text FROM chunks WHERE doc_id=? ORDER BY seq LIMIT 5", (doc_id,)
            ).fetchall()
        if not rows:
            return ""
        return max((r["text"] for r in rows), key=len)[:limit]

    # ---- 写入（一个 doc 一个事务）----
    def write_doc(self, doc: DocRecord, content_hash: str, chunks: list[tuple[str, str]]):
        """chunks: [(chunk_id, text)]；分词结果在此计算并缓存。"""
        from .bm25 import tokenize

        rows = [
            (cid, doc.doc_id, i, text, json.dumps(tokenize(text), ensure_ascii=False),
             doc.title, doc.source, doc.category, doc.path, doc.url)
            for i, (cid, text) in enumerate(chunks)
        ]
        with self._lock, self._tx() as conn:
            conn.execute("DELETE FROM chunks WHERE doc_id=?", (doc.doc_id,))
            conn.execute(
                "INSERT INTO docs(doc_id,source,title,category,path,url,updated_at,"
                "content_hash,meta_hash,n_chunks) VALUES(?,?,?,?,?,?,?,?,?,?) "
                "ON CONFLICT(doc_id) DO UPDATE SET source=excluded.source,title=excluded.title,"
                "category=excluded.category,path=excluded.path,url=excluded.url,"
                "updated_at=excluded.updated_at,content_hash=excluded.content_hash,"
                "meta_hash=excluded.meta_hash,n_chunks=excluded.n_chunks",
                (doc.doc_id, doc.source, doc.title, doc.category, doc.path,
                 doc.url, doc.updated_at, content_hash, doc.meta_hash(), len(chunks)),
            )
            conn.executemany(
                f"INSERT OR REPLACE INTO chunks({_CHUNK_COLS}) "
                "VALUES(?,?,?,?,?,?,?,?,?,?)",
                rows,
            )

    def delete_doc(self, doc_id: str):
        with self._lock, self._tx() as conn:
            conn.execute("DELETE FROM chunks WHERE doc_id=?", (doc_id,))
            conn.execute("DELETE FROM docs WHERE doc_id=?", (doc_id,))

    def stats(self) -> dict:
        with self._read() as conn:
            per_source = {
                r["source"]: {"docs": r["d"], "chunks": r["c"]}
                for r in conn.execute(
                    "SELECT source, COUNT(DISTINCT doc_id) d, COUNT(*) c "
                    "FROM chunks GROUP BY source"
                )
            }
            for r in conn.execute("SELECT DISTINCT source FROM docs"):
                per_source.setdefault(r["source"], {"docs": 0, "chunks": 0})
            total_docs = conn.execute("SELECT COUNT(*) c FROM docs").fetchone()["c"]
        return {
            "total_docs": total_docs,
            "total_chunks": sum(v["chunks"] for v in per_source.values()),
            "per_source": per_source,
        }
