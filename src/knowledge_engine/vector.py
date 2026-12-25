"""向量路：EmbeddingProvider（fastembed / openai 兼容 / dummy）+ ChromaDB 封装。"""
from __future__ import annotations

import hashlib
import logging
import math
import re
import threading
import time
from pathlib import Path

import chromadb

from .config import Settings

log = logging.getLogger(__name__)

_RETRYABLE_STATUS = {429, 500, 502, 503, 504}
_DUMMY_TERM_RE = re.compile(r"[a-zA-Z0-9]+|[\u4e00-\u9fff]")


# ------------------------------------------------------------ providers ----
class EmbeddingProvider:
    dim: int = 0

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        raise NotImplementedError

    def embed_query(self, text: str) -> list[float]:
        raise NotImplementedError

    def close(self) -> None:
        return None


class FastEmbedProvider(EmbeddingProvider):
    """ONNX 本地推理：BAAI/bge-small-zh-v1.5（512 维，CPU 毫秒级）。"""

    def __init__(self, model_name: str, batch_size: int = 64):
        from fastembed import TextEmbedding

        self._batch_size = max(1, int(batch_size))
        self._model = TextEmbedding(model_name=model_name, batch_size=self._batch_size)
        self.dim = len(next(iter(self._model.embed(["测试"]))))
        log.info("fastembed 就绪: %s (dim=%d, batch=%d)", model_name, self.dim, self._batch_size)

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        return [
            list(map(float, v))
            for v in self._model.embed(texts, batch_size=self._batch_size)
        ]

    def embed_query(self, text: str) -> list[float]:
        return [list(map(float, v)) for v in self._model.query_embed([text])][0]


class OpenAIProvider(EmbeddingProvider):
    """OpenAI 兼容 /embeddings 接口（SiliconFlow、vLLM 等均可）。"""

    def __init__(self, base_url: str, api_key: str, model: str, batch_size: int = 32,
                 max_retries: int = 2, transport=None):
        import httpx

        self._http = httpx.Client(
            base_url=base_url.rstrip("/"), timeout=60.0, transport=transport
        )
        self._key = api_key
        self._model = model
        self._batch = max(1, int(batch_size))
        self._max_retries = max(0, int(max_retries))
        try:
            probe = self._request_batch(["测试"])
            self.dim = len(probe[0])
        except Exception:
            self._http.close()
            raise
        log.info("openai embedding 就绪: %s (dim=%d)", model, self.dim)

    def _headers(self) -> dict[str, str]:
        return {"Authorization": f"Bearer {self._key}"}

    def _request_batch(self, batch_texts: list[str]) -> list[list[float]]:
        import httpx

        last_err: Exception | None = None
        for attempt in range(self._max_retries + 1):
            try:
                resp = self._http.post(
                    "/embeddings",
                    headers=self._headers(),
                    json={"model": self._model, "input": batch_texts},
                )
                if resp.status_code in _RETRYABLE_STATUS and attempt < self._max_retries:
                    time.sleep(0.2 * (2 ** attempt))
                    continue
                resp.raise_for_status()
                payload = resp.json()
                data = payload.get("data")
                if not isinstance(data, list) or len(data) != len(batch_texts):
                    raise ValueError(
                        f"embedding 响应数量异常: 期望 {len(batch_texts)}, 实际 {len(data) if isinstance(data, list) else 'invalid'}"
                    )
                # 按 index 排序，防止 OpenAI 兼容后端乱序返回导致向量错位
                ordered = sorted(data, key=lambda d: d.get("index", 0))
                return [list(map(float, d["embedding"])) for d in ordered]
            except (httpx.TransportError, httpx.TimeoutException) as exc:
                last_err = exc
                if attempt < self._max_retries:
                    time.sleep(0.2 * (2 ** attempt))
                    continue
                raise
        if last_err is not None:
            raise last_err
        raise RuntimeError("embedding 请求重试耗尽")

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        out: list[list[float]] = []
        for i in range(0, len(texts), self._batch):
            out.extend(self._request_batch(texts[i:i + self._batch]))
        return out

    def embed_query(self, text: str) -> list[float]:
        return self.embed_documents([text])[0]

    def close(self) -> None:
        self._http.close()

    def __enter__(self) -> OpenAIProvider:
        return self

    def __exit__(self, *args) -> None:
        self.close()


class DummyProvider(EmbeddingProvider):
    """确定性哈希向量：测试 / CI 用，不下载任何模型。汉字按单字+相邻 bigram 哈希。"""

    def __init__(self, dim: int = 256):
        self.dim = dim

    @staticmethod
    def _terms(text: str) -> list[str]:
        pieces = _DUMMY_TERM_RE.findall(text.lower())
        han = [p for p in pieces if len(p) == 1]
        return pieces + [a + b for a, b in zip(han, han[1:])]

    def _vec(self, text: str) -> list[float]:
        v = [0.0] * self.dim
        for tok in self._terms(text) or [text]:
            h = int.from_bytes(hashlib.md5(tok.encode("utf-8")).digest()[:4], "big")
            v[h % self.dim] += 1.0
        norm = math.sqrt(sum(x * x for x in v)) or 1.0
        return [x / norm for x in v]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._vec(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._vec(text)


def make_provider(s: Settings) -> EmbeddingProvider:
    name = (s.embedding_provider or "fastembed").lower()
    if name == "fastembed":
        return FastEmbedProvider(s.embed_model, s.embed_batch_size)
    if name == "openai":
        if not (s.openai_base_url and s.openai_api_key):
            raise SystemExit("KE_EMBEDDING_PROVIDER=openai 需要设置 KE_OPENAI_BASE_URL / KE_OPENAI_API_KEY")
        return OpenAIProvider(s.openai_base_url, s.openai_api_key, s.openai_embed_model, s.embed_batch_size)
    if name == "dummy":
        return DummyProvider()
    raise SystemExit(f"未知 embedding provider: {name}")


# -------------------------------------------------------------- reranker ----
def make_reranker(s: Settings):
    """交叉编码器重排：ONNX 直跑（无 Torch）。失败则优雅降级为无重排。"""
    if not s.enable_rerank or (s.embedding_provider or "").lower() == "dummy":
        return None
    try:
        from .rerank import OnnxCrossEncoder

        r = OnnxCrossEncoder(s.rerank_model, max_length=s.rerank_max_length)
        log.info("reranker 就绪: %s (max_length=%d)", s.rerank_model, s.rerank_max_length)
        return r
    except Exception as e:  # 模型下载失败等，退化为无重排
        log.warning("reranker 初始化失败，已禁用重排: %s", e)
        return None


# --------------------------------------------------------------- chroma ----
class VectorStore:
    """ChromaDB 持久化集合（cosine 空间，线程安全封装）。"""

    def __init__(self, chroma_dir: str | Path):
        from chromadb.config import Settings as ChromaSettings

        self._lock = threading.RLock()
        self._client = chromadb.PersistentClient(
            path=str(chroma_dir),
            settings=ChromaSettings(anonymized_telemetry=False),
        )
        self.collection = self._client.get_or_create_collection(
            name="chunks", metadata={"hnsw:space": "cosine"}
        )
        try:
            self.collection.count()
        except Exception as e:
            # 严禁在临时锁/权限/内存异常时静默 reset 抹除持久向量库！
            log.error("Chroma 集合健康检查失败（拒绝自动清空以防数据丢失）: %s", e)
            raise RuntimeError(
                f"Chroma 集合不可用（{e}）；请检查文件锁/磁盘状态，确需重建请显式执行 build --full"
            ) from e

    def count(self) -> int:
        with self._lock:
            return int(self.collection.count())

    def reset(self) -> None:
        with self._lock:
            try:
                self._client.delete_collection("chunks")
            except Exception as e:
                log.warning("delete_collection('chunks') 异常（继续重建）: %s", e)
            self.collection = self._client.get_or_create_collection(
                name="chunks", metadata={"hnsw:space": "cosine"}
            )

    def upsert(self, ids: list[str], vectors: list[list[float]], metas: list[dict]) -> None:
        if not ids:
            return
        with self._lock:
            self.collection.upsert(ids=ids, embeddings=vectors, metadatas=metas)

    def delete_doc(self, doc_id: str) -> None:
        with self._lock:
            self.collection.delete(where={"doc_id": {"$eq": doc_id}})

    def delete_ids(self, ids: list[str]) -> None:
        if not ids:
            return
        with self._lock:
            for i in range(0, len(ids), 500):
                self.collection.delete(ids=ids[i:i + 500])

    def all_ids(self) -> set[str]:
        with self._lock:
            res = self.collection.get(include=[])
            return set(res.get("ids") or [])

    def update_doc_meta(self, doc_id: str, title: str, source: str, category: str) -> int:
        """同步仅元数据变更到 Chroma，防止向量路 category/title 过滤陈旧。"""
        with self._lock:
            res = self.collection.get(where={"doc_id": {"$eq": doc_id}}, include=[])
            ids = res.get("ids") or []
            if not ids:
                return 0
            meta = {
                "doc_id": doc_id,
                "title": (title or "")[:200],
                "source": source or "",
                "category": (category or "")[:100],
            }
            self.collection.update(ids=ids, metadatas=[meta] * len(ids))
            return len(ids)

    def query(self, vector: list[float], k: int, source: str | None = None,
              category: str | None = None) -> list[tuple[str, float]]:
        if k <= 0:
            return []
        conds = []
        if source:
            conds.append({"source": {"$eq": source}})
        if category:
            conds.append({"category": {"$eq": category}})
        where = None
        if len(conds) > 1:
            where = {"$and": conds}
        elif conds:
            where = conds[0]

        with self._lock:
            total = int(self.collection.count())
            if total == 0:
                return []
            res = self.collection.query(
                query_embeddings=[vector],
                n_results=min(k, total),
                where=where,
                include=["distances"],
            )
        ids = (res.get("ids") or [[]])[0]
        dists = (res.get("distances") or [[]])[0]
        out: list[tuple[str, float]] = []
        for cid, d in zip(ids, dists):
            if d is None:
                continue
            df = float(d)
            if not math.isfinite(df):
                continue
            sim = 1.0 - df  # cosine 距离 → 相似度
            if math.isfinite(sim):
                out.append((cid, sim))
        return out
