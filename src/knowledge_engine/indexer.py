"""索引构建：全量 / 增量。

一致性保护（v2，按外部审查加固）：
- 跨进程构建锁：防止多个构建并发写库；残留锁超过阈值视为死锁并清除；
- 来源离线保护：某来源本次加载 0 篇但库内有其文档（外置盘断连等），
  跳过该来源的删除，避免误清整个来源；
- 指纹包含生效 embedding 模型（openai provider 用 openai_embed_model）与全部分块参数；
- meta-hash：标题/分类/路径/URL 变更只更新元数据行，不触发重新嵌入；
- 向量双向对账：SQLite 有而 Chroma 缺失 → 补嵌；Chroma 有而 SQLite 没有 → 删孤儿。
"""
from __future__ import annotations

import logging
import os
import time
from collections import Counter
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path

from .chunker import CHUNKER_VERSION, ChunkParams, chunk_doc
from .config import Settings
from .loaders import load_all
from .schemas import DocRecord
from .store import Store
from .vector import EmbeddingProvider, VectorStore

log = logging.getLogger(__name__)

LOCK_STALE_SECONDS = 4 * 3600  # 全量构建实测约 1 小时，超时视为死锁残留


@contextmanager
def build_lock(store_dir: Path, stale_seconds: int = LOCK_STALE_SECONDS):
    """跨进程单写者锁：O_CREAT|O_EXCL 抢占，残留锁按 mtime 年龄判定。"""
    lock = Path(store_dir) / "build.lock"
    while True:
        try:
            fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            os.write(fd, str(os.getpid()).encode())
            os.close(fd)
            break
        except FileExistsError:
            try:
                age = time.time() - lock.stat().st_mtime
            except OSError:
                continue
            if age > stale_seconds:
                log.warning("清除疑似残留的构建锁（%.0f 小时前）", age / 3600)
                lock.unlink(missing_ok=True)
                continue
            raise RuntimeError(
                f"另一个索引构建正在进行（{lock}，已 {int(age)}s）。"
                f"若确认无构建在跑，可删除该锁文件后重试。"
            )
    try:
        yield
    finally:
        lock.unlink(missing_ok=True)


def chunk_params(s: Settings) -> ChunkParams:
    return ChunkParams(s.chunk_size, s.chunk_overlap, s.min_chunk_chars, s.max_chunks_per_doc)


def _fingerprint(s: Settings) -> str:
    effective_model = s.embed_model
    if (s.embedding_provider or "").lower() == "openai":
        effective_model = s.openai_embed_model  # 实际生效的模型，防止混用向量空间
    # CHUNKER_VERSION：分块代码变更（如加标题头）必须使指纹失效，强制重嵌
    return f"{CHUNKER_VERSION}|{chunk_params(s).fingerprint()}|{effective_model}|{s.embedding_provider}"


def _embed_rows(rows, chroma: VectorStore, embedder: EmbeddingProvider, batch: int = 64):
    """rows: 带 chunk_id/text/source 等 field 的对象列表，分批嵌入并写入 Chroma。"""
    total = len(rows)
    t0 = time.time()
    for i in range(0, total, batch):
        part = rows[i:i + batch]
        vectors = embedder.embed_documents([r.text for r in part])
        chroma.upsert(
            ids=[r.chunk_id for r in part],
            vectors=vectors,
            metas=[
                {"doc_id": r.doc_id, "title": (r.doc_title or "")[:200],
                 "source": r.source or "", "category": (r.category or "")[:100]}
                for r in part
            ],
        )
        done = min(i + batch, total)
        rate = done / max(time.time() - t0, 1e-6)
        log.info("embedding %d/%d (%.0f chunks/s)", done, total, rate)


def build_index(s: Settings, store: Store, chroma: VectorStore, embedder: EmbeddingProvider,
                full: bool = False) -> dict:
    with build_lock(Path(s.store_dir)):
        return _build_index(s, store, chroma, embedder, full)


def _build_index(s: Settings, store: Store, chroma: VectorStore, embedder: EmbeddingProvider,
                 full: bool) -> dict:
    fp = _fingerprint(s)
    stored_fp = store.get_meta("fingerprint")
    if full or (stored_fp and stored_fp != fp):
        log.info("指纹变化（%s → %s）或强制全量：清空重建", stored_fp or "无", fp)
        full = True

    params = chunk_params(s)
    t0 = time.time()
    docs = load_all(s)
    loaded_counts = Counter(d.source for d in docs)
    log.info("共加载 %d 篇文档（%s）", len(docs), dict(loaded_counts))

    if full:
        chroma.reset()
        import sqlite3
        with store._tx() as conn:
            conn.execute("DELETE FROM docs")
            conn.execute("DELETE FROM chunks")

    hashes = store.all_doc_hashes()
    meta_hashes = store.all_doc_meta_hashes()
    id2source = {d["doc_id"]: d["source"] for d in store.all_docs()}

    # 来源离线保护：库里有该来源的文档、本次却加载了 0 篇（断连/误配置），
    # 不把它当成"文档全部消失"，跳过删除。真要移除来源请用 build --full。
    suspect_sources: set[str] = set()
    if not full:
        suspect_sources = {
            src for src in {id2source[d] for d in hashes if d in id2source}
            if loaded_counts.get(src, 0) == 0
        }
        if suspect_sources:
            log.warning("来源离线保护：本次加载 0 篇但库内有文档，跳过删除 %s", suspect_sources)

    current_ids = {d.doc_id for d in docs}
    gone = [
        doc_id for doc_id in hashes
        if doc_id not in current_ids and id2source.get(doc_id) not in suspect_sources
    ]
    changed: list[DocRecord] = []
    meta_changed: list[DocRecord] = []
    for d in docs:
        ch, mh = d.content_hash(), d.meta_hash()
        if hashes.get(d.doc_id) != ch:
            changed.append(d)
        elif meta_hashes.get(d.doc_id) != mh:
            meta_changed.append(d)

    log.info("增量统计：变更 %d 篇，仅元数据 %d 篇，删除 %d 篇，未变 %d 篇%s",
             len(changed), len(meta_changed), len(gone),
             len(docs) - len(changed) - len(meta_changed),
             f"，离线保护来源 {suspect_sources}" if suspect_sources else "")

    # 删除消失文档
    for doc_id in gone:
        store.delete_doc(doc_id)
        chroma.delete_doc(doc_id)

    # 变更文档：先清 Chroma 旧向量（块数可能变少，防陈旧），再重写 SQLite
    for idx, d in enumerate(changed):
        chroma.delete_doc(d.doc_id)
        pieces = chunk_doc(d, params)
        cids = [(f"{d.doc_id}::{i:04d}", text) for i, text in enumerate(pieces)]
        store.write_doc(d, d.content_hash(), cids)
        if (idx + 1) % 200 == 0:
            log.info("分块进度 %d/%d docs", idx + 1, len(changed))

    # 仅元数据变更：更新 docs 与 chunks 冗余列，不重新嵌入
    for d in meta_changed:
        store.update_doc_meta(d, d.meta_hash())
    if meta_changed:
        log.info("元数据更新 %d 篇（不重嵌；Chroma 内 category/title 将在下次内容变更时同步）",
                 len(meta_changed))

    # 向量双向对账：补缺失 + 清孤儿
    all_rows = store.all_chunks()
    sqlite_ids = {r.chunk_id for r in all_rows}
    existing_ids = set(chroma.collection.get(include=[])["ids"])
    orphans = sorted(existing_ids - sqlite_ids)
    if orphans:
        log.info("对账：清理 Chroma 孤儿向量 %d 条", len(orphans))
        for i in range(0, len(orphans), 500):
            chroma.collection.delete(ids=orphans[i:i + 500])
    missing = [r for r in all_rows if r.chunk_id not in existing_ids]
    log.info("向量对账：库内 %d 块，缺失 %d 块待嵌入，孤儿 %d 条",
             len(existing_ids), len(missing), len(orphans))
    _embed_rows(missing, chroma, embedder)

    stats = store.stats()
    elapsed = time.time() - t0
    summary = {
        "mode": "full" if full else "incremental",
        "docs_seen": len(docs),
        "docs_changed": len(changed),
        "docs_meta_only": len(meta_changed),
        "docs_deleted": len(gone),
        "chunks_embedded": len(missing),
        "orphans_removed": len(orphans),
        "offline_protected_sources": sorted(suspect_sources),
        "total_docs": stats["total_docs"],
        "total_chunks": stats["total_chunks"],
        "elapsed_sec": round(elapsed, 1),
        "finished_at": datetime.now().isoformat(timespec="seconds"),
    }
    store.set_meta("fingerprint", fp)
    store.set_meta("last_build", str(summary))
    log.info("构建完成: %s", summary)
    return summary
