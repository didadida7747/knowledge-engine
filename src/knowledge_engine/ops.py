"""运维工具：索引库备份 / 恢复（SQLite + Chroma 打包为 zip）。

设计约束（v3 安全加固）：
- backup/restore 显式接收 store_dir，测试必须传临时目录，禁止隐式依赖全局配置；
- 归档内路径一律相对 store_dir 本身（不再相对其父目录）；
- WAL checkpoint 在获取 build_lock 之后执行且严格关闭 SQLite 连接，确保快照一致且无句柄泄漏；
- 恢复时使用 Path.is_relative_to 防前缀碰撞路径穿越，并限流防 Zip Bomb 内存/磁盘耗尽。
"""
from __future__ import annotations

import logging
import os
import sqlite3
import zipfile
from datetime import datetime
from pathlib import Path, PurePosixPath

from .config import _find_project_root, load_settings
from .indexer import build_lock

log = logging.getLogger(__name__)

MAX_RESTORE_FILES = 50_000
MAX_RESTORE_FILE_BYTES = 2 * 1024 ** 3      # 单文件上限 2 GiB
MAX_RESTORE_TOTAL_BYTES = 8 * 1024 ** 3     # 总解压上限 8 GiB
_COPY_CHUNK_BYTES = 64 * 1024


def _checkpoint_wal(db_path: Path) -> None:
    if not db_path.exists():
        return
    conn = sqlite3.connect(str(db_path), timeout=10.0)
    try:
        conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    finally:
        conn.close()


def backup(out_path: str | None = None, store_dir: str | Path | None = None) -> Path:
    """备份整个 store。store_dir 缺省取全局配置；测试显式传 tmp 目录。"""
    s_dir = Path(store_dir) if store_dir else load_settings().store_dir
    if not s_dir.exists():
        raise FileNotFoundError(f"store 目录不存在: {s_dir}")

    if out_path:
        out = Path(out_path)
    else:
        out = _find_project_root() / "backups" / \
            f"ke-backup-{datetime.now().strftime('%Y%m%d-%H%M%S')}.zip"
    out.parent.mkdir(parents=True, exist_ok=True)

    n = 0
    with build_lock(s_dir):
        try:
            _checkpoint_wal(s_dir / "engine.sqlite3")
        except Exception as e:
            log.warning("WAL checkpoint 失败（继续备份）: %s", e)

        with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
            for p in sorted(s_dir.rglob("*")):
                if (
                    p.is_file()
                    and p.name != "build.lock"
                    and not p.name.endswith(("-wal", "-shm"))
                ):
                    z.write(p, p.relative_to(s_dir))  # 关键：相对 store_dir 本身
                    n += 1
    log.info("备份完成: %s（%d 个文件，%.1f MB）", out, n, out.stat().st_size / 1e6)
    return out


def _safe_restore_target(info: zipfile.ZipInfo, s_dir: Path, resolved_root: Path) -> Path:
    raw_name = info.filename.replace("\\", "/")
    if not raw_name or raw_name.startswith("/") or ":" in raw_name.split("/", 1)[0]:
        raise ValueError(f"归档条目含非法绝对路径，拒绝恢复: {info.filename}")

    parts = PurePosixPath(raw_name).parts
    if not parts:
        raise ValueError(f"归档条目路径为空，拒绝恢复: {info.filename}")
    # 兼容历史归档（相对父目录，前缀 ke-store/）：剥掉一层
    if parts[0] == s_dir.name and len(parts) > 1:
        parts = parts[1:]

    rel = Path(*parts)
    if rel.is_absolute():
        raise ValueError(f"归档条目为绝对路径，拒绝恢复: {info.filename}")

    target = (s_dir / rel).resolve()
    # 使用 Path.is_relative_to 防前缀碰撞（例如 store vs store-evil）
    if not target.is_relative_to(resolved_root) or target == resolved_root:
        raise ValueError(f"归档条目越界，拒绝恢复: {info.filename}")
    return target


def _restore_sqlite_online(tmp_db: Path, target: Path) -> None:
    """当目标 SQLite 存在活跃 WAL 句柄（如 Windows WinError 32）时，用官方在线备份 API 原子恢复。"""
    src = sqlite3.connect(str(tmp_db), timeout=10.0)
    dst = sqlite3.connect(str(target), timeout=10.0)
    try:
        src.backup(dst)
        try:
            dst.execute("PRAGMA wal_checkpoint(TRUNCATE)")
        except sqlite3.Error:
            pass
    finally:
        dst.close()
        src.close()


def _extract_entry_stream(
    z: zipfile.ZipFile,
    info: zipfile.ZipInfo,
    dst_path: Path,
    max_file_bytes: int,
    max_total_bytes: int,
    total_bytes: int,
) -> int:
    written = 0
    with z.open(info, "r") as src, dst_path.open("wb") as dst:
        while True:
            chunk = src.read(_COPY_CHUNK_BYTES)
            if not chunk:
                break
            written += len(chunk)
            total_bytes += len(chunk)
            if written > max_file_bytes or total_bytes > max_total_bytes:
                dst.close()
                dst_path.unlink(missing_ok=True)
                raise ValueError(
                    f"归档实际解压体积超限（疑似 Zip Bomb），已中止: {info.filename}"
                )
            dst.write(chunk)
    return total_bytes


def restore(
    zip_path: str,
    store_dir: str | Path | None = None,
    max_files: int = MAX_RESTORE_FILES,
    max_file_bytes: int = MAX_RESTORE_FILE_BYTES,
    max_total_bytes: int = MAX_RESTORE_TOTAL_BYTES,
) -> Path:
    """恢复备份到指定 store_dir。显式传参；路径穿越与超大炸弹条目直接拒绝。"""
    s_dir = Path(store_dir) if store_dir else load_settings().store_dir
    s_dir.mkdir(parents=True, exist_ok=True)
    resolved_root = s_dir.resolve()

    n = 0
    total_bytes = 0
    with zipfile.ZipFile(zip_path) as z:
        infos = [info for info in z.infolist() if not info.is_dir()]
        if len(infos) > max_files:
            raise ValueError(f"归档文件数量超限（{len(infos)} > {max_files}），拒绝恢复")

        # 先全量预检路径与声明大小，避免中途报错留下半成品
        targets: list[tuple[zipfile.ZipInfo, Path]] = []
        declared_total = 0
        for info in infos:
            if info.file_size > max_file_bytes:
                raise ValueError(f"归档单文件过大，拒绝恢复: {info.filename}")
            declared_total += info.file_size
            if declared_total > max_total_bytes:
                raise ValueError("归档解压总体积超限，拒绝恢复")
            targets.append((info, _safe_restore_target(info, s_dir, resolved_root)))

        for info, target in targets:
            target.parent.mkdir(parents=True, exist_ok=True)
            use_online_sqlite = False
            # 恢复 SQLite 主库前优先清除残留 WAL/SHM；若侧车被占用则切换至 SQLite 在线备份 API
            if target.suffix.lower() in (".sqlite3", ".sqlite", ".db") and target.exists():
                for sidecar in (f"{target.name}-wal", f"{target.name}-shm"):
                    sc_path = target.with_name(sidecar)
                    if sc_path.exists():
                        try:
                            sc_path.unlink()
                        except OSError:
                            use_online_sqlite = True
                            break

            if use_online_sqlite:
                tmp_db = target.with_name(f".{target.name}.restore.{os.getpid()}.tmp")
                try:
                    total_bytes = _extract_entry_stream(
                        z, info, tmp_db, max_file_bytes, max_total_bytes, total_bytes
                    )
                    _restore_sqlite_online(tmp_db, target)
                finally:
                    tmp_db.unlink(missing_ok=True)
            else:
                total_bytes = _extract_entry_stream(
                    z, info, target, max_file_bytes, max_total_bytes, total_bytes
                )
            n += 1

    log.info("恢复完成: %s → %s（%d 个文件，%.1f MB；如服务在运行请调用 /admin/reload）",
             zip_path, s_dir, n, total_bytes / 1e6)
    return s_dir
