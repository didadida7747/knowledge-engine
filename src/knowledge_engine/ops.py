"""运维工具：索引库备份 / 恢复（SQLite + Chroma 打包为 zip）。

设计约束（v2，修复嵌套副本事故）：
- backup/restore 显式接收 store_dir，测试必须传临时目录，禁止隐式依赖全局配置；
- 归档内路径一律相对 store_dir 本身（不再相对其父目录）；
- 恢复时校验每个条目解析后仍在 store_dir 内（防路径穿越）；
- 备份前获取构建锁：拿不到锁说明有索引写入，宁可失败也不产生不一致快照。
"""
from __future__ import annotations

import logging
import sqlite3
import zipfile
from datetime import datetime
from pathlib import Path

from .config import _find_project_root, load_settings
from .indexer import build_lock

log = logging.getLogger(__name__)


def backup(out_path: str | None = None, store_dir: str | Path | None = None) -> Path:
    """备份整个 store。store_dir 缺省取全局配置；测试显式传 tmp 目录。"""
    s_dir = Path(store_dir) if store_dir else load_settings().store_dir
    if not s_dir.exists():
        raise FileNotFoundError(f"store 目录不存在: {s_dir}")
    try:
        sqlite3.connect(str(s_dir / "engine.sqlite3")).execute("PRAGMA wal_checkpoint(TRUNCATE)")
    except Exception as e:
        log.warning("WAL checkpoint 失败（继续备份）: %s", e)

    if out_path:
        out = Path(out_path)
    else:
        out = _find_project_root() / "backups" / \
            f"ke-backup-{datetime.now().strftime('%Y%m%d-%H%M%S')}.zip"
    out.parent.mkdir(parents=True, exist_ok=True)

    n = 0
    with build_lock(s_dir):
        with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
            for p in sorted(s_dir.rglob("*")):
                if p.is_file() and p.name != "build.lock":
                    z.write(p, p.relative_to(s_dir))  # 关键：相对 store_dir 本身
                    n += 1
    log.info("备份完成: %s（%d 个文件，%.1f MB）", out, n, out.stat().st_size / 1e6)
    return out


def restore(zip_path: str, store_dir: str | Path | None = None) -> Path:
    """恢复备份到指定 store_dir。显式传参；路径穿越条目直接拒绝。"""
    s_dir = Path(store_dir) if store_dir else load_settings().store_dir
    s_dir.mkdir(parents=True, exist_ok=True)
    resolved_root = s_dir.resolve()
    n = 0
    with zipfile.ZipFile(zip_path) as z:
        for info in z.infolist():
            if info.is_dir():
                continue
            rel = Path(info.filename)
            # 兼容历史归档（相对父目录，前缀 ke-store/）：剥掉一层
            if rel.parts and rel.parts[0] == s_dir.name:
                rel = Path(*rel.parts[1:])
            target = (s_dir / rel).resolve()
            if not str(target).startswith(str(resolved_root)):
                raise ValueError(f"归档条目越界，拒绝恢复: {info.filename}")
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(z.read(info))
            n += 1
    log.info("恢复完成: %s → %s（%d 个文件；如服务在运行请调用 /admin/reload）",
             zip_path, s_dir, n)
    return s_dir
