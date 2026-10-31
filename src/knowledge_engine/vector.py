"""向量路：EmbeddingProvider（fastembed / openai 兼容 / dummy）+ ChromaDB 封装。"""
from __future__ import annotations

import hashlib
import logging
import math
import struct

import chromadb

from .config import Settings

log = logging.getLogger(__name__)


# ------------------------------------------------------------ providers ----
class EmbeddingProvider:
    dim: int = 0

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        raise NotImplementedError

    def embed_query(self, text: str) -> list[float]:
        raise NotImplementedError


class FastEmbedProvider(EmbeddingProvider):
    """ONNX 本地推理：BAAI/bge-small-zh-v1.5（512 维，CPU 毫秒级）。"""

    def __init__(self, model_name: str, batch_size: int = 64):
        from fastembed import TextEmbedding

        self._model = TextEmbedding(model_name=model_name, batch_size=batch_size)
        self.dim = len(next(iter(self._model.embed(["测试"]))))
        log.info("fastembed 就绪: %s (dim=%d)", model_name, self.dim)

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [list(map(float, v)) for v in self._model.embed(texts, batch_size=64)]

    def embed_query(self, text: str) -> list[float]:
        return [list(map(float, v)) for v in self._model.query_embed([text])][0]


class OpenAIProvider(EmbeddingProvider):
    """OpenAI 兼容 /embeddings 接口（SiliconFlow、vLLM 等均可）。"""

    def __init__(self, base_url: str, api_key: str, model: str, batch_size: int = 32):
        import httpx

        self._http = httpx.Client(base_url=base_url.rstrip("/"), timeout=60)
        self._key, self._model, self._batch = api_key, model, batch_size
        resp = self._http.post(
            "/embeddings", headers=self._headers(),
            json={"model": model, "input": ["测试"]},
        )
        resp.raise_for_status()
        self.dim = len(resp.json()["data"][0]["embedding"])
        log.info("openai embedding 就绪: %s (dim=%d)", model, self.dim)

    def _headers(self):
        return {"Authorization": f"Bearer {self._key}"}

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        out = []
        for i in range(0, len(texts), self._batch):
            resp = self._http.post(
                "/embeddings", headers=self._headers(),
                json={"model": self._model, "input": texts[i:i + self._batch]},
            )
            resp.raise_for_status()
            out.extend(d["embedding"] for d in resp.json()["data"])
        return out

    def embed_query(self, text: str) -> list[float]:
        return self.embed_documents([text])[0]


class DummyProvider(EmbeddingProvider):
    """确定性哈希向量：测试 / CI 用，不下载任何模型。汉字按单字+相邻 bigram 哈希。"""

    def __init__(self, dim: int = 256):
        self.dim = dim

    @staticmethod
    def _terms(text: str) -> list[str]:
        import re

        pieces = re.findall(r"[a-zA-Z0-9]+|[\u4e00-\u9fff]", text.lower())
        han = [p for p in pieces if len(p) == 1]
        return pieces + [a + b for a, b in zip(han, han[1:])]

    def _vec(self, text: str) -> list[float]:
        v = [0.0] * self.dim
        for tok in self._terms(text) or [text]:
            h = int.from_bytes(hashlib.md5(tok.encode("utf-8")).digest()[:4], "big")
            v[h % self.dim] += 1.0
        norm = math.sqrt(sum(x * x for x in v)) or 1.0
        return [x / norm for x in v]

    def embed_documents(self, texts):
        return [self._vec(t) for t in texts]

    def embed_query(self, text):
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
    """ChromaDB 持久化集合（cosine 空间）。"""

    def __init__(self, chroma_dir):
        from chromadb.config import Settings as ChromaSettings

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
            # 构建中断可能留下损坏的 HNSW 头文件；丢掉向量段，
            # 索引器的「向量对账」自愈会全量补嵌（SQLite 文本层未受损）
            log.warning("Chroma 集合损坏（%s），已重建空集合等待自愈", e)
            self.reset()

    def reset(self):
        self._client.delete_collection("chunks")
        self.collection = self._client.get_or_create_collection(
            name="chunks", metadata={"hnsw:space": "cosine"}
        )

    def upsert(self, ids, vectors, metas):
        if not ids:
            return
        self.collection.upsert(ids=ids, embeddings=vectors, metadatas=metas)

    def delete_doc(self, doc_id: str):
        self.collection.delete(where={"doc_id": {"$eq": doc_id}})

    def query(self, vector: list[float], k: int, source: str | None = None,
              category: str | None = None):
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
        res = self.collection.query(
            query_embeddings=[vector], n_results=min(k, self.collection.count() or 1),
            where=where, include=["distances"],
        )
        ids, dists = res["ids"][0], res["distances"][0]
        return list(zip(ids, [1.0 - d for d in dists]))  # cosine 距离 → 相似度
