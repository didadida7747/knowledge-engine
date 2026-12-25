"""SQLite 持久层：docs / chunks / meta。

chunks 里冗余文档元数据并缓存 jieba 分词结果，服务启动时
BM25 直接从 tokens 列建索引，不用重新分词。
"""
from __future__ import annotations

import json
import logging
import sqlite3
import threading
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

from .schemas import DocRecord

log = logging.getLogger(__name__)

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
_WRITE_BUSY_MS = 10_000
_READ_BUSY_MS = 5_000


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


def _parse_tokens(raw: str | None, chunk_id: str) -> list[str]:
    if not raw:
        return []
    try:
        parsed = json.loads(raw)
        return parsed if isinstance(parsed, list) else []
    except (json.JSONDecodeError, TypeError) as exc:
        log.warning("损坏的 tokens JSON (%s)，回退为空列表: %s", chunk_id, exc)
        return []


def _row_to_chunk(r: sqlite3.Row) -> ChunkRow:
    return ChunkRow(
        r["chunk_id"], r["doc_id"], r["seq"], r["text"],
        _parse_tokens(r["tokens"], r["chunk_id"]),
        r["doc_title"] or "", r["source"] or "", r["category"] or "",
        r["path"] or "", r["url"] or "",
    )


def _ro_uri(db_path: str) -> str:
    """将本地路径转为安全的 SQLite 只读 URI（正确转义 %, #, ?, 空格与中文）。"""
    return f"{Path(db_path).resolve().as_uri()}?mode=ro"


class Store:
    def __init__(self, db_path: str | Path, read_only: bool = False):
        self.db_path = str(db_path)
        self._ro_uri = _ro_uri(self.db_path)
        self._lock = threading.Lock()
        if not read_only:
            with self._lock, self._tx() as conn:
                conn.execute("PRAGMA journal_mode=WAL")
                conn.execute("PRAGMA synchronous=NORMAL")
                conn.executescript(_SCHEMA)
                # 轻量迁移：旧库补 meta_hash 列（元数据变更检测）
                cols = {r[1] for r in conn.execute("PRAGMA table_info(docs)")}
                if "meta_hash" not in cols:
                    conn.execute("ALTER TABLE docs ADD COLUMN meta_hash TEXT")

    @contextmanager
    def _tx(self):
        conn = sqlite3.connect(
            self.db_path, timeout=_WRITE_BUSY_MS / 1000.0, check_same_thread=False
        )
        conn.row_factory = sqlite3.Row
        try:
            conn.execute(f"PRAGMA busy_timeout={_WRITE_BUSY_MS}")
            with conn:  # 自动提交/回滚事务
                yield conn
        finally:
            conn.close()

    @contextmanager
    def _read(self):
        conn = sqlite3.connect(
            self._ro_uri, uri=True, timeout=_READ_BUSY_MS / 1000.0, check_same_thread=False
        )
        conn.row_factory = sqlite3.Row
        try:
            conn.execute(f"PRAGMA busy_timeout={_READ_BUSY_MS}")
            yield conn
        finally:
            conn.close()

    # ---- meta ----
    def get_meta(self, key: str, default: str = "") -> str:
        with self._read() as conn:
            row = conn.execute("SELECT value FROM meta WHERE key=?", (key,)).fetchone()
        return row["value"] if row else default

    def set_meta(self, key: str, value: str) -> None:
        with self._lock, self._tx() as conn:
            conn.execute(
                "INSERT INTO meta(key,value) VALUES(?,?) "
                "ON CONFLICT(key) DO UPDATE SET value=excluded.value",
                (key, str(value)),
            )

    def clear_all(self, clear_fingerprint: bool = False) -> None:
        """原子清空 docs/chunks（全量重建用，统一经 _lock 串行化）。"""
        with self._lock, self._tx() as conn:
            conn.execute("DELETE FROM chunks")
            conn.execute("DELETE FROM docs")
            if clear_fingerprint:
                conn.execute("DELETE FROM meta WHERE key='fingerprint'")

    # ---- docs ----
    def all_doc_hashes(self) -> dict[str, str]:
        with self._read() as conn:
            rows = conn.execute("SELECT doc_id, content_hash FROM docs").fetchall()
        return {r["doc_id"]: r["content_hash"] for r in rows}

    def all_doc_meta_hashes(self) -> dict[str, str]:
        with self._read() as conn:
            rows = conn.execute("SELECT doc_id, meta_hash FROM docs").fetchall()
        return {r["doc_id"]: (r["meta_hash"] or "") for r in rows}

    def update_doc_meta(self, doc: DocRecord, meta_hash: str) -> None:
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
            rows = conn.execute(
                "SELECT doc_id, source, category, path, title FROM docs"
            ).fetchall()
        return [
            {
                "doc_id": r["doc_id"],
                "source": r["source"] or "",
                "category": r["category"] or "",
                "path": r["path"] or "",
                "title": r["title"] or "",
            }
            for r in rows
        ]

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

    def window_with_seq(self, doc_id: str, seq: int, radius: int = 1) -> list[tuple[int, str]]:
        """同一文档内 [seq-radius, seq+radius] 的 (seq, text)，按 seq 升序返回。"""
        if radius < 0:
            return []
        with self._read() as conn:
            rows = conn.execute(
                "SELECT seq, text FROM chunks WHERE doc_id=? AND seq BETWEEN ? AND ? ORDER BY seq",
                (doc_id, seq - radius, seq + radius),
            ).fetchall()
        return [(int(r["seq"]), r["text"]) for r in rows]

    def window(self, doc_id: str, seq: int, radius: int = 1) -> list[str]:
        """同一文档内 [seq-radius, seq+radius] 的块文本，按序返回（small-to-big 扩展用）。"""
        return [text for _, text in self.window_with_seq(doc_id, seq, radius)]

    def first_chunk_text(self, doc_id: str, limit: int = 1200) -> str:
        with self._read() as conn:
            r = conn.execute(
                "SELECT text FROM chunks WHERE doc_id=? ORDER BY seq LIMIT 1", (doc_id,)
            ).fetchone()
        return (r["text"] if r else "")[:limit]

    def first_chunk_ids(self) -> dict[str, str]:
        """每个文档的首块 chunk_id（按最小 seq 选取，兼容非 0 起始或空洞）。"""
        with self._read() as conn:
            rows = conn.execute(
                "SELECT c.doc_id, c.chunk_id FROM chunks c "
                "INNER JOIN (SELECT doc_id, MIN(seq) AS min_seq FROM chunks GROUP BY doc_id) m "
                "ON c.doc_id = m.doc_id AND c.seq = m.min_seq"
            ).fetchall()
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
    def write_doc(self, doc: DocRecord, content_hash: str, chunks: list[tuple[str, str]]) -> None:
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

    def delete_doc(self, doc_id: str) -> None:
        with self._lock, self._tx() as conn:
            conn.execute("DELETE FROM chunks WHERE doc_id=?", (doc_id,))
            conn.execute("DELETE FROM docs WHERE doc_id=?", (doc_id,))

    def stats(self) -> dict:
        """在单一读事务快照内统计文档/块规模，避免并发写入导致跨查询口径不一致。"""
        with self._read() as conn:
            conn.execute("BEGIN")
            try:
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
            finally:
                conn.rollback()
        return {
            "total_docs": total_docs,
            "total_chunks": sum(v["chunks"] for v in per_source.values()),
            "per_source": per_source,
        }
