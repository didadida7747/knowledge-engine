"""四种来源的文档加载器，统一产出 DocRecord。"""
from __future__ import annotations

import fnmatch
import hashlib
import json
import logging
import re
import urllib.parse
from collections import Counter
from datetime import datetime
from pathlib import Path

from .config import Settings
from .schemas import DocRecord

log = logging.getLogger(__name__)

MD_EXT = {".md", ".markdown", ".txt"}
_MAX_PDF_PAGES = 80


def _excluded(rel: str, patterns: list[str]) -> bool:
    rel_win = rel.replace("\\", "/")
    return any(fnmatch.fnmatch(rel_win, p) or fnmatch.fnmatch(rel_win.lower(), p.lower()) for p in patterns)


def _short_hash(s: str) -> str:
    return hashlib.sha1(s.encode("utf-8")).hexdigest()[:10]


def _is_within(path: Path, root: Path) -> bool:
    """判断解析后的 path 是否位于 root 内（防符号链接或 .. 路径穿越）。"""
    try:
        return path.resolve().is_relative_to(root.resolve())
    except OSError:
        return False


def _read_text_safe(path: Path) -> str | None:
    """多编码回退读取文本：UTF-8-SIG → UTF-8 → GB18030 → UTF-8(replace)。"""
    try:
        raw = path.read_bytes()
    except OSError as exc:
        log.warning("读取文件失败，已跳过 %s: %s", path, exc)
        return None
    for enc in ("utf-8-sig", "utf-8", "gb18030"):
        try:
            return raw.decode(enc)
        except UnicodeDecodeError:
            continue
    log.warning("文件编码非 UTF-8/GB18030，已使用 replace 降级读取: %s", path)
    return raw.decode("utf-8", errors="replace")


def _mtime_iso(path: Path) -> str:
    try:
        return datetime.fromtimestamp(path.stat().st_mtime).isoformat(timespec="seconds")
    except OSError as exc:
        log.warning("读取文件 mtime 失败 %s: %s", path, exc)
        return ""


# ---------------------------------------------------------------- doubao ----
def load_doubao(s: Settings) -> list[DocRecord]:
    """豆包知识库：直接吃手机站构建产物 content.json（title/cat/plain/src 全齐）。"""
    if not s.doubao_content_json or not s.doubao_content_json.exists():
        log.warning("doubao content.json 不存在，跳过: %s", s.doubao_content_json)
        return []
    try:
        raw = json.loads(s.doubao_content_json.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        log.warning("doubao content.json 读取或解析失败，已跳过 %s: %s", s.doubao_content_json, exc)
        return []
    if not isinstance(raw, dict):
        log.warning("doubao content.json 根节点非对象，已跳过: %s", s.doubao_content_json)
        return []

    cat_names = {
        c["id"]: c.get("name", c["id"])
        for c in raw.get("cats", [])
        if isinstance(c, dict) and "id" in c
    }
    built_at = str(raw.get("builtAt", "") or "")
    root_resolved = s.doubao_root.resolve() if s.doubao_root else None
    docs: list[DocRecord] = []
    for d in raw.get("docs", []):
        if not isinstance(d, dict) or not d.get("id"):
            continue
        text = (d.get("plain") or d.get("data") or "").strip()
        if not text:
            continue
        src = str(d.get("src") or "").strip()
        path = ""
        if src and s.doubao_root:
            candidate = s.doubao_root / src
            if root_resolved is not None and _is_within(candidate, root_resolved):
                path = str(candidate)
            else:
                log.warning("doubao 文档 src 越界，已置空 path: doc_id=%s src=%s", d["id"], src)
        doc_id = str(d["id"])
        docs.append(
            DocRecord(
                doc_id=doc_id,
                source="doubao",
                title=str(d.get("title") or src or doc_id),
                category=str(cat_names.get(d.get("cat"), d.get("cat") or "未分类")),
                path=path,
                url=f"{s.doubao_site_url.rstrip('/')}#/doc/{urllib.parse.quote(doc_id, safe='')}",
                text=text,
                updated_at=built_at,
            )
        )
    log.info("doubao: %d docs from %s", len(docs), s.doubao_content_json)
    return docs


# --------------------------------------------------------------- obsidian ----
_FRONTMATTER = re.compile(r"^---\s*\n(.*?)\n---\s*\n?", re.S)
_H1 = re.compile(r"^#\s+(.+)$", re.M)
_WIKILINK = re.compile(r"\[\[([^\]|#]*)(?:#[^\]|]*)?(?:\|([^\]]*))?\]\]")


def _clean_markdown(text: str) -> tuple[str, str | None, list[str]]:
    """剥掉 frontmatter，解出标题与 tags，正文保留。"""
    fm_title, fm_tags = None, []
    m = _FRONTMATTER.match(text)
    body = text
    if m:
        fm = m.group(1)
        body = text[m.end():]
        t = re.search(r"^title:\s*(.+)$", fm, re.M)
        if t:
            fm_title = t.group(1).strip().strip("\"'")
        tags = re.search(r"^tags:\s*(\[.*\]|.+)$", fm, re.M)
        if tags:
            fm_tags = [x.strip("[]\"' ") for x in tags.group(1).split(",") if x.strip("[]\"' ")]
    # [[笔记名|别名]] -> 别名或笔记名；![[嵌入]] -> 去掉
    body = re.sub(r"!\[\[[^\]]*\]\]", " ", body)
    body = _WIKILINK.sub(lambda m: (m.group(2) or m.group(1) or "").strip(), body)
    return body, fm_title, fm_tags


def _doc_id_for_source(source: str, path: Path) -> str:
    return f"{source}:{_short_hash(str(path))}"


def _folder_url(path: Path) -> str:
    return "file:///" + urllib.parse.quote(str(path).replace("\\", "/"))


def load_obsidian(s: Settings) -> list[DocRecord]:
    if not s.obsidian_vault or not s.obsidian_vault.exists():
        log.warning("obsidian vault 不存在，跳过: %s", s.obsidian_vault)
        return []
    vault_root = s.obsidian_vault.resolve()
    docs: list[DocRecord] = []
    for p in sorted(s.obsidian_vault.rglob("*.md")):
        if not _is_within(p, vault_root):
            log.warning("obsidian 跳过越界符号链接: %s", p)
            continue
        rel = p.relative_to(s.obsidian_vault).as_posix()
        if _excluded(rel, s.exclude_globs) or p.name.startswith("."):
            continue
        raw = _read_text_safe(p)
        if raw is None or len(raw.strip()) < 30:
            continue
        body, fm_title, _tags = _clean_markdown(raw)
        if len(body.strip()) < 30:
            continue
        h1 = _H1.search(body)
        title = fm_title or (h1.group(1).strip() if h1 else p.stem)
        cat = rel.split("/")[0] if "/" in rel else "根目录"
        docs.append(
            DocRecord(
                doc_id=_doc_id_for_source("obsidian", p),
                source="obsidian",
                title=title,
                category=cat,
                path=str(p),
                url="obsidian://open?vault="
                + urllib.parse.quote(s.obsidian_vault.name)
                + "&file="
                + urllib.parse.quote(rel),
                text=body.strip(),
                updated_at=_mtime_iso(p),
            )
        )
    log.info("obsidian: %d docs from %s", len(docs), s.obsidian_vault)
    return docs


# ----------------------------------------------------------- 通用文件夹 ----
def load_folder(s: Settings, root: Path, source: str) -> list[DocRecord]:
    """个人资源库 / 找实习：md / txt 直接读，pdf 可选解析。"""
    if not root.exists():
        log.warning("%s 目录不存在，跳过: %s", source, root)
        return []
    root_resolved = root.resolve()
    docs: list[DocRecord] = []
    for p in sorted(root.rglob("*")):
        try:
            if not p.is_file():
                continue
        except OSError:
            continue
        if not _is_within(p, root_resolved):
            log.warning("%s 跳过越界符号链接: %s", source, p)
            continue
        rel = p.relative_to(root).as_posix()
        if _excluded(rel, s.exclude_globs):
            continue
        ext = p.suffix.lower()
        text = ""
        if ext in MD_EXT:
            text = _read_text_safe(p) or ""
        elif ext == ".pdf":
            text = _read_pdf(p)
        if len(text.strip()) < 30:
            continue
        h1 = _H1.search(text)
        title = h1.group(1).strip() if h1 else p.stem
        cat = rel.split("/")[0] if "/" in rel else root.name
        docs.append(
            DocRecord(
                doc_id=_doc_id_for_source(source, p),
                source=source,
                title=title,
                category=cat,
                path=str(p),
                url=_folder_url(p),
                text=text.strip(),
                updated_at=_mtime_iso(p),
            )
        )
    log.info("%s: %d docs from %s", source, len(docs), root)
    return docs


def _read_pdf(p: Path) -> str:
    try:
        from pypdf import PdfReader
    except ImportError:
        return ""
    try:
        reader = PdfReader(str(p))
    except Exception as exc:
        log.warning("PDF 打开失败，已跳过 %s: %s", p, exc)
        return ""
    total_pages = len(reader.pages)
    if total_pages > _MAX_PDF_PAGES:
        log.warning("PDF 页数超过上限（%d > %d），仅提取前 %d 页: %s",
                    total_pages, _MAX_PDF_PAGES, _MAX_PDF_PAGES, p)
    parts: list[str] = []
    for idx, page in enumerate(reader.pages[:_MAX_PDF_PAGES]):
        try:
            parts.append(page.extract_text() or "")
        except Exception as exc:
            log.warning("PDF 第 %d 页提取失败，已跳过 (%s): %s", idx + 1, p, exc)
    return "\n".join(parts)


# ---------------------------------------------------------------- registry ----
def load_all(s: Settings) -> list[DocRecord]:
    enabled = set(s.enabled_sources or [])
    docs: list[DocRecord] = []
    if "doubao" in enabled:
        docs += load_doubao(s)
    if "obsidian" in enabled:
        docs += load_obsidian(s)
    if "resources" in enabled and s.extra_folders:
        docs += load_folder(s, s.extra_folders[0], "resources")
    if "internship" in enabled and len(s.extra_folders) > 1:
        docs += load_folder(s, s.extra_folders[1], "internship")
    counts = Counter(d.doc_id for d in docs)
    dup = {doc_id for doc_id, cnt in counts.items() if cnt > 1}
    if dup:
        raise ValueError(f"doc_id 冲突: {dup}")
    return docs
