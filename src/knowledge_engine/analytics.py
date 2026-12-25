"""查询缓存（进程内 LRU）与查询日志（SQLite，支撑热点分析）。"""
from __future__ import annotations

import copy
import math
import sqlite3
import threading
from collections import OrderedDict
from contextlib import contextmanager
from datetime import datetime, timedelta
from pathlib import Path


class QueryCache:
    """检索结果 LRU 缓存（线程安全，读写深拷贝防调用方污染缓存）。

    key 里混入索引版本（last_build 摘要），重建索引后旧缓存自然失效。
    """

    def __init__(self, maxsize: int = 256):
        self._data: OrderedDict = OrderedDict()
        self._lock = threading.Lock()
        self._maxsize = max(1, int(maxsize))
        self.hits = 0
        self.misses = 0

    def get(self, key):
        with self._lock:
            if key not in self._data:
                self.misses += 1
                return None
            self._data.move_to_end(key)
            self.hits += 1
            return copy.deepcopy(self._data[key])

    def put(self, key, value) -> None:
        cloned = copy.deepcopy(value)
        with self._lock:
            self._data[key] = cloned
            self._data.move_to_end(key)
            while len(self._data) > self._maxsize:
                self._data.popitem(last=False)

    def clear(self) -> None:
        with self._lock:
            self._data.clear()

    def stats(self) -> dict:
        with self._lock:
            total = self.hits + self.misses
            return {
                "size": len(self._data),
                "hits": self.hits,
                "misses": self.misses,
                "hit_rate": round(self.hits / total, 3) if total else 0.0,
            }


def _cosine(a: list[float], b: list[float]) -> float:
    if not a or not b or len(a) != len(b):
        return -1.0
    dot = 0.0
    na = nb = 0.0
    for x, y in zip(a, b):
        xf, yf = float(x), float(y)
        dot += xf * yf
        na += xf * xf
        nb += yf * yf
    denom = math.sqrt(na) * math.sqrt(nb)
    if denom <= 0.0 or not math.isfinite(denom):
        return -1.0
    sim = dot / denom
    return sim if math.isfinite(sim) else -1.0


class SemanticCache:
    """语义缓存（借鉴 GPTCache）：query 向量余弦相似超过阈值即命中。

    与 QueryCache 分工：精确匹配走 QueryCache（零成本）；
    精确未命中时才查语义缓存（一次向量比对，微秒级）。
    外层 prefix 桶与桶内条目均带 LRU 上限，杜绝内存无限增长。
    """

    def __init__(self, threshold: float = 0.97, maxsize: int = 128, max_buckets: int = 64):
        self.threshold = threshold
        self.maxsize = max(1, int(maxsize))
        self.max_buckets = max(1, int(max_buckets))
        self.hits = 0
        self._lock = threading.Lock()
        self._buckets: OrderedDict[tuple, OrderedDict] = OrderedDict()

    def lookup(self, prefix: tuple, qvec: list[float]):
        """返回 (query, body_deepcopy, sim) 或 None。"""
        qvec_list = [float(x) for x in qvec]
        with self._lock:
            bucket = self._buckets.get(prefix)
            if not bucket:
                return None
            self._buckets.move_to_end(prefix)
            best_key, best_sim = None, -1.0
            for key, (vec, _body) in bucket.items():
                sim = _cosine(qvec_list, vec)
                if sim > best_sim:
                    best_key, best_sim = key, sim
            if best_key is None or best_sim < self.threshold:
                return None
            bucket.move_to_end(best_key)
            self.hits += 1
            return best_key, copy.deepcopy(bucket[best_key][1]), best_sim

    def put(self, prefix: tuple, query_text: str, qvec: list[float], body) -> None:
        qvec_list = [float(x) for x in qvec]
        cloned = copy.deepcopy(body)
        with self._lock:
            bucket = self._buckets.get(prefix)
            if bucket is None:
                bucket = OrderedDict()
                self._buckets[prefix] = bucket
            self._buckets.move_to_end(prefix)
            while len(self._buckets) > self.max_buckets:
                self._buckets.popitem(last=False)
            bucket[query_text] = (qvec_list, cloned)
            bucket.move_to_end(query_text)
            while len(bucket) > self.maxsize:
                bucket.popitem(last=False)

    def clear(self) -> None:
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

    复用引擎 SQLite 文件（独立连接 + WAL），连接严格在 contextmanager 内关闭，
    并按保留策略定期裁剪历史日志防无限膨胀。
    """

    def __init__(self, db_path: str | Path, max_rows: int = 50_000):
        self.db_path = str(db_path)
        self._max_rows = max(100, int(max_rows))
        self._lock = threading.Lock()
        self._writes = 0
        with self._lock, self._conn() as conn:
            conn.execute("PRAGMA journal_mode=WAL")
            conn.executescript(_SCHEMA)

    @contextmanager
    def _conn(self):
        conn = sqlite3.connect(self.db_path, check_same_thread=False, timeout=10.0)
        conn.row_factory = sqlite3.Row
        try:
            conn.execute("PRAGMA busy_timeout=5000")
            with conn:
                yield conn
        finally:
            conn.close()

    def log(self, query: str, endpoint: str = "/search", mode: str = "", k: int = 0,
            source: str | None = None, category: str | None = None,
            latency_ms: float = 0, n_hits: int = 0, top_doc_id: str = "",
            cache_hit: int = 0) -> None:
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
            self._writes += 1
            if self._writes % 200 == 0:
                conn.execute(
                    "DELETE FROM queries WHERE id NOT IN "
                    "(SELECT id FROM queries ORDER BY id DESC LIMIT ?)",
                    (self._max_rows,),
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
            return int(conn.execute("SELECT COUNT(*) c FROM queries").fetchone()["c"])
