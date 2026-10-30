"""ops 层：备份/恢复 roundtrip——完全隔离在 tmp，绝不触碰真实 ke-store。

事故复盘：旧版 backup 归档路径相对 store_dir 的父目录、restore 却解压到 store_dir，
且测试未隔离真实配置，导致 D:\\ke-store 下嵌套出 9 层副本（562MB）。

Windows 注意：chromadb 持久客户端持有 chroma.sqlite3 句柄，文件级 rmtree 会
PermissionError——"灾难"用 API 级 reset() 模拟；恢复后的验证全部用全新实例。
"""
import sqlite3
import zipfile
from pathlib import Path

from knowledge_engine.bm25 import BM25Index
from knowledge_engine.ops import backup, restore
from knowledge_engine.retriever import HybridRetriever
from knowledge_engine.store import Store
from knowledge_engine.vector import VectorStore


def test_backup_restore_roundtrip(tmp_path, engine):
    store_dir = Path(engine.s.store_dir)
    assert engine.store.doc_count() == 4  # fixture 索引有数据

    # 1) 备份：归档路径必须相对 store_dir 本身（不得出现 store_dir 名字的前缀）
    out = backup(out_path=str(tmp_path / "bk.zip"), store_dir=store_dir)
    names = zipfile.ZipFile(out).namelist()
    assert names, "归档不能为空"
    assert all(not n.startswith(f"{store_dir.name}/") for n in names), \
        f"归档路径不应带 store_dir 前缀（会嵌套）: {names[:3]}"
    assert "engine.sqlite3" in names

    # 2) 模拟灾难：清空 SQLite + API 级清空向量集合（不删文件，绕开 Windows 句柄）
    with sqlite3.connect(engine.s.db_path) as conn:
        conn.execute("DELETE FROM docs")
        conn.execute("DELETE FROM chunks")
    engine.chroma.reset()
    assert Store(engine.s.db_path).doc_count() == 0

    # 3) 恢复到同一 store_dir，用全新实例验证数据完整
    restore(str(out), store_dir=store_dir)
    st2 = Store(engine.s.db_path)
    vs2 = VectorStore(engine.s.chroma_dir)
    assert st2.doc_count() == 4, "恢复后 docs 应完整"
    assert vs2.collection.count() == st2.stats()["total_chunks"], "Chroma 与 SQLite 应一致"

    # 4) 恢复后的索引可正常检索（全新检索器，不依赖旧客户端句柄）
    r2 = HybridRetriever(engine.s, st2, vs2, engine.embedder, BM25Index(st2.all_chunks()))
    hits = r2.search("RAG", k=3)
    assert hits and hits[0].doc_id == "d001"


def test_restore_rejects_path_traversal(tmp_path, engine):
    store_dir = Path(engine.s.store_dir)
    evil = tmp_path / "evil.zip"
    with zipfile.ZipFile(evil, "w") as z:
        z.writestr("../escape.txt", "pwned")
    try:
        restore(str(evil), store_dir=store_dir)
        raised = False
    except ValueError:
        raised = True
    assert raised, "路径穿越条目必须被拒绝"
    assert not (store_dir.parent / "escape.txt").exists()
