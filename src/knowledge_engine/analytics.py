"""查询缓存（进程内 LRU）与查询日志（SQLite，支撑热点分析）。"""
from __future__ import annotations

import sqlite3
import threading
from collections import OrderedDict
from datetime import datetime, timedelta


class QueryCache:
    """检索结果 LRU 缓存。

    key 里混入索引版本（last_build 摘要），重建索引后旧缓存自然失效。
    """

    def __init__(self, maxsize: int = 256):
        self._data: OrderedDict = OrderedDict()
        self._lock = threading.Lock()
        self._maxsize = maxsize
        self.hits = 0
        self.misses = 0

    def get(self, key):
        with self._lock:
            if key not in self._data:
                self.misses += 1
                return None
            self._data.move_to_end(key)
            self.hits += 1
            return self._data[key]

    def put(self, key, value):
        with self._lock:
            self._data[key] = value
            self._data.move_to_end(key)
            while len(self._data) > self._maxsize:
                self._data.popitem(last=False)

    def clear(self):
        with self._lock:
            self._data.clear()

    def stats(self) -> dict:
        total = self.hits + self.misses
        return {
            "size": len(self._data),
            "hits": self.hits,
            "misses": self.misses,
            "hit_rate": round(self.hits / total, 3) if total else 0.0,
        }


def _cosine(a: list[float], b: list[float]) -> float:
    dot = 0.0
    na = nb = 0.0
    for x, y in zip(a, b):
        dot += x * y
        na += x * x
        nb += y * y
    return dot / ((na ** 0.5) * (nb ** 0.5) or 1.0)


class SemanticCache:
    """语义缓存（借鉴 GPTCache）：query 向量余弦相似超过阈值即命中。

    与 QueryCache 分工：精确匹配走 QueryCache（零成本）；
    精确未命中时才查语义缓存（一次向量比对，微秒级）。
    阈值保守取 0.97——低于此值同义改写命中率好看但误命中风险大。
    """

    def __init__(self, threshold: float = 0.97, maxsize: int = 128):
        self.threshold = threshold
        self.maxsize = maxsize
        self.hits = 0
        self._lock = threading.Lock()
        self._buckets: dict[tuple, OrderedDict] = {}  # prefix(过滤条件+版本) -> {query: (vec, body)}

    def lookup(self, prefix: tuple, qvec: list[float]):
        """返回 (query, body, sim) 或 None。"""
        with self._lock:
            bucket = self._buckets.get(prefix)
            if not bucket:
                return None
            best_key, best_sim = None, -1.0
            for key, (vec, _body) in bucket.items():
                sim = _cosine(qvec, vec)
                if sim > best_sim:
                    best_key, best_sim = key, sim
            if best_sim < self.threshold:
                return None
            bucket.move_to_end(best_key)
            self.hits += 1
            return best_key, bucket[best_key][1], best_sim

    def put(self, prefix: tuple, query_text: str, qvec: list[float], body):
        with self._lock:
            bucket = self._buckets.setdefault(prefix, OrderedDict())
            bucket[query_text] = (qvec, body)
            bucket.move_to_end(query_text)
            while len(bucket) > self.maxsize:
                bucket.popitem(last=False)

    def clear(self):
        with self._lock:
            self._buckets.clear()


_SCHEMA = """
CREATE TABLE IF NOT EXISTS queries(
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  ts TEXT NOT NULL,
  query TEXT NOT NULL,
  endpoint TEXT NOT NULL DEFAULT '/search',
  mode TEXT, k INTEGER, source TEXT, category TEXT,
  latency_ms REAL, n_hits INTEGER, top_doc_id TEXT,
  cache_hit INTEGER DEFAULT 0
);
CREATE INDEX IF NOT EXISTS idx_queries_ts ON queries(ts);
CREATE INDEX IF NOT EXISTS idx_queries_query ON queries(query);
"""


class QueryLog:
    """每次 /search /ask 落一行，/stats/trending 出热点问题。

    复用引擎 SQLite 文件（独立连接 + WAL），零额外依赖。
    """

    def __init__(self, db_path):
        self.db_path = str(db_path)
        self._lock = threading.Lock()
        with self._conn() as conn:
            conn.executescript(_SCHEMA)

    def _conn(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path, check_same_thread=False, timeout=30)
        conn.row_factory = sqlite3.Row
        return conn

    def log(self, query: str, endpoint: str = "/search", mode: str = "", k: int = 0,
            source: str | None = None, category: str | None = None,
            latency_ms: float = 0, n_hits: int = 0, top_doc_id: str = "",
            cache_hit: int = 0):
        row = (
            datetime.now().isoformat(timespec="seconds"), query[:300], endpoint,
            mode, k, source or "", category or "", latency_ms, n_hits, top_doc_id, cache_hit,
        )
        with self._lock, self._conn() as conn:
            conn.execute(
                "INSERT INTO queries(ts,query,endpoint,mode,k,source,category,"
                "latency_ms,n_hits,top_doc_id,cache_hit) VALUES(?,?,?,?,?,?,?,?,?,?,?)",
                row,
            )

    def trending(self, days: int = 7, limit: int = 10) -> list[dict]:
        since = (datetime.now() - timedelta(days=days)).isoformat(timespec="seconds")
        with self._conn() as conn:
            rows = conn.execute(
                "SELECT query, COUNT(*) n, MAX(ts) last_asked, AVG(latency_ms) avg_ms "
                "FROM queries WHERE ts >= ? AND cache_hit = 0 "
                "GROUP BY query ORDER BY n DESC, last_asked DESC LIMIT ?",
                (since, limit),
            ).fetchall()
        return [dict(r) for r in rows]

    def total(self) -> int:
        with self._conn() as conn:
            return conn.execute("SELECT COUNT(*) c FROM queries").fetchone()["c"]
