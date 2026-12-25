"""索引构建：全量 / 增量。

一致性保护（v3 架构加固）：
- 跨进程构建锁：O_CREAT|O_EXCL 原子抢占 + PID 存活探测 + 原子 rename 回收死锁，杜绝 TOCTOU 与 FD 泄漏；
- 来源离线保护：某来源本次加载 0 篇但库内有其文档（外置盘断连等），跳过该来源的删除；
- 指纹包含生效 embedding 模型与全部分块参数；全量重建前先探活 embedder 并清空旧 fingerprint，防半成品状态；
- meta-hash：标题/分类/路径/URL 变更同步更新 SQLite 与 Chroma 元数据，不触发重嵌；
- 向量双向对账：SQLite 有而 Chroma 缺失 → 补嵌；Chroma 有而 SQLite 没有 → 删孤儿。
"""
from __future__ import annotations

import json
import logging
import math
import os
import sys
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

LOCK_STALE_SECONDS = 4 * 3600  # 全量构建实测约 1 小时，超时且进程失活视为死锁残留


def _pid_alive(pid: int) -> bool:
    """跨平台检查 PID 是否仍在运行。"""
    if pid <= 0:
        return False
    if sys.platform == "win32":
        import ctypes

        PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
        STILL_ACTIVE = 259
        handle = ctypes.windll.kernel32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, pid)
        if not handle:
            return False
        try:
            exit_code = ctypes.c_ulong()
            if ctypes.windll.kernel32.GetExitCodeProcess(handle, ctypes.byref(exit_code)):
                return exit_code.value == STILL_ACTIVE
            return True
        finally:
            ctypes.windll.kernel32.CloseHandle(handle)
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True


def _read_lock_pid(lock: Path) -> int | None:
    try:
        first_line = lock.read_text(encoding="utf-8").splitlines()[0].strip()
        return int(first_line)
    except Exception:
        return None


@contextmanager
def build_lock(store_dir: Path, stale_seconds: int = LOCK_STALE_SECONDS):
    """跨进程单写者锁：O_CREAT|O_EXCL 抢占 + PID 存活探测 + 原子 rename 清除残留锁。"""
    lock = Path(store_dir) / "build.lock"
    my_pid = os.getpid()
    token = f"{my_pid}\n{time.time():.6f}\n"

    while True:
        try:
            fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            try:
                os.write(fd, token.encode("utf-8"))
            finally:
                os.close(fd)
            break
        except FileExistsError:
            try:
                st = lock.stat()
                age = time.time() - st.st_mtime
            except OSError:
                continue
            holder_pid = _read_lock_pid(lock)
            holder_dead = holder_pid is not None and not _pid_alive(holder_pid)
            if age > stale_seconds or (holder_dead and age > 5.0):
                # 原子 rename 抢占过期锁再删除，避免两进程同时看到过期锁时误删新锁
                stale_tmp = lock.with_name(f"build.lock.stale.{my_pid}.{time.time_ns()}")
                try:
                    os.replace(lock, stale_tmp)
                    log.warning("清除疑似残留的构建锁（pid=%s, %.1f 秒前）", holder_pid, age)
                    stale_tmp.unlink(missing_ok=True)
                except OSError:
                    stale_tmp.unlink(missing_ok=True)
                continue
            raise RuntimeError(
                f"另一个索引构建正在进行（{lock}，pid={holder_pid}，已 {int(age)}s）。"
                f"若确认无构建在跑，可删除该锁文件后重试。"
            )
    try:
        yield
    finally:
        # 仅释放自己持有的锁，防止异常场景误删他人锁文件
        if _read_lock_pid(lock) == my_pid:
            lock.unlink(missing_ok=True)


def chunk_params(s: Settings) -> ChunkParams:
    return ChunkParams(s.chunk_size, s.chunk_overlap, s.min_chunk_chars, s.max_chunks_per_doc)


def _fingerprint(s: Settings) -> str:
    effective_model = s.embed_model
    if (s.embedding_provider or "").lower() == "openai":
        effective_model = s.openai_embed_model  # 实际生效的模型，防止混用向量空间
    # CHUNKER_VERSION：分块代码变更（如加标题头）必须使指纹失效，强制重嵌
    return f"{CHUNKER_VERSION}|{chunk_params(s).fingerprint()}|{effective_model}|{s.embedding_provider}"


def _validate_vectors(vectors: list[list[float]], expected: int) -> None:
    if len(vectors) != expected:
        raise ValueError(f"embedding 输出条数不匹配: 期望 {expected}, 实际 {len(vectors)}")
    for idx, vec in enumerate(vectors):
        if not vec or not all(math.isfinite(float(x)) for x in vec):
            raise ValueError(f"第 {idx} 条 embedding 含空向量或 NaN/Inf")


def _embed_rows(rows, chroma: VectorStore, embedder: EmbeddingProvider, batch: int = 64) -> None:
    """rows: 带 chunk_id/text/source 等 field 的对象列表，分批嵌入并校验后写入 Chroma。"""
    if not rows:
        return
    batch = max(1, int(batch))
    total = len(rows)
    t0 = time.time()
    for i in range(0, total, batch):
        part = rows[i:i + batch]
        vectors = embedder.embed_documents([r.text for r in part])
        _validate_vectors(vectors, len(part))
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
        # 清库前先探活 embedder，避免不可用时白白抹除旧库；同时清掉旧 fingerprint 防半成品
        probe_vec = embedder.embed_query("healthcheck")
        _validate_vectors([probe_vec], 1)
        chroma.reset()
        store.clear_all(clear_fingerprint=True)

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

    # 删除消失文档：先删 Chroma 再删 SQLite（若中断，SQLite 仍留记录，下次可重删）
    for doc_id in gone:
        chroma.delete_doc(doc_id)
        store.delete_doc(doc_id)

    # 变更文档：先分块，再清 Chroma 旧向量与重写 SQLite
    for idx, d in enumerate(changed):
        pieces = chunk_doc(d, params)
        cids = [(f"{d.doc_id}::{i:04d}", text) for i, text in enumerate(pieces)]
        chroma.delete_doc(d.doc_id)
        store.write_doc(d, d.content_hash(), cids)
        if (idx + 1) % 200 == 0:
            log.info("分块进度 %d/%d docs", idx + 1, len(changed))

    # 仅元数据变更：同步更新 SQLite 与 Chroma 元数据，不重新嵌入
    chroma_meta_updated = 0
    for d in meta_changed:
        store.update_doc_meta(d, d.meta_hash())
        try:
            chroma_meta_updated += chroma.update_doc_meta(
                d.doc_id, d.title, d.source, d.category
            )
        except Exception as exc:
            log.warning("Chroma 元数据同步失败 (%s): %s", d.doc_id, exc)
    if meta_changed:
        log.info("元数据更新 %d 篇（同步 Chroma 向量元数据 %d 条，不重嵌）",
                 len(meta_changed), chroma_meta_updated)

    # 向量双向对账：补缺失 + 清孤儿
    all_rows = store.all_chunks()
    sqlite_ids = {r.chunk_id for r in all_rows}
    existing_ids = chroma.all_ids()
    orphans = sorted(existing_ids - sqlite_ids)
    if orphans:
        log.info("对账：清理 Chroma 孤儿向量 %d 条", len(orphans))
        chroma.delete_ids(orphans)
    missing = [r for r in all_rows if r.chunk_id not in existing_ids]
    log.info("向量对账：库内 %d 块，缺失 %d 块待嵌入，孤儿 %d 条",
             len(existing_ids), len(missing), len(orphans))
    _embed_rows(missing, chroma, embedder, batch=s.embed_batch_size)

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
    store.set_meta("last_build", json.dumps(summary, ensure_ascii=False))
    log.info("构建完成: %s", summary)
    return summary
