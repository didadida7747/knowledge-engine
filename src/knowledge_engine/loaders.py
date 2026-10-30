"""四种来源的文档加载器，统一产出 DocRecord。"""
from __future__ import annotations

import fnmatch
import hashlib
import json
import logging
import re
import urllib.parse
from datetime import datetime
from pathlib import Path

from .config import Settings
from .schemas import DocRecord

log = logging.getLogger(__name__)

MD_EXT = {".md", ".markdown", ".txt"}


def _excluded(rel: str, patterns: list[str]) -> bool:
    rel_win = rel.replace("\\", "/")
    return any(fnmatch.fnmatch(rel_win, p) or fnmatch.fnmatch(rel_win.lower(), p.lower()) for p in patterns)


def _short_hash(s: str) -> str:
    return hashlib.sha1(s.encode("utf-8")).hexdigest()[:10]


# ---------------------------------------------------------------- doubao ----
def load_doubao(s: Settings) -> list[DocRecord]:
    """豆包知识库：直接吃手机站构建产物 content.json（title/cat/plain/src 全齐）。"""
    raw = json.loads(s.doubao_content_json.read_text(encoding="utf-8"))
    cat_names = {c["id"]: c.get("name", c["id"]) for c in raw.get("cats", [])}
    built_at = raw.get("builtAt", "")
    docs = []
    for d in raw.get("docs", []):
        text = (d.get("plain") or d.get("data") or "").strip()
        if not text:
            continue
        src = d.get("src") or ""
        path = str(s.doubao_root / src) if src else ""
        docs.append(
            DocRecord(
                doc_id=d["id"],
                source="doubao",
                title=d.get("title") or src,
                category=cat_names.get(d.get("cat"), d.get("cat") or "未分类"),
                path=path,
                url=f"{s.doubao_site_url.rstrip('/')}#/doc/{d['id']}",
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
    docs = []
    for p in sorted(s.obsidian_vault.rglob("*.md")):
        rel = p.relative_to(s.obsidian_vault).as_posix()
        if _excluded(rel, s.exclude_globs) or p.name.startswith("."):
            continue
        try:
            raw = p.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue
        if len(raw.strip()) < 30:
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
                updated_at=datetime.fromtimestamp(p.stat().st_mtime).isoformat(timespec="seconds"),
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
    docs = []
    for p in sorted(root.rglob("*")):
        if not p.is_file():
            continue
        rel = p.relative_to(root).as_posix()
        if _excluded(rel, s.exclude_globs):
            continue
        ext = p.suffix.lower()
        text = ""
        if ext in MD_EXT:
            text = p.read_text(encoding="utf-8", errors="ignore")
        elif ext == ".pdf":
            text = _read_pdf(p)
        if len(text.strip()) < 30:
            continue
        h1 = _H1.search(text)
        title = (h1.group(1).strip() if h1 else p.stem)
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
                updated_at=datetime.fromtimestamp(p.stat().st_mtime).isoformat(timespec="seconds"),
            )
        )
    log.info("%s: %d docs from %s", source, len(docs), root)
    return docs


def _read_pdf(p: Path) -> str:
    try:
        from pypdf import PdfReader

        try:
            reader = PdfReader(str(p))
        except Exception:
            return ""
        return "\n".join((page.extract_text() or "") for page in reader.pages[:80])
    except ImportError:
        return ""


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
    ids = [d.doc_id for d in docs]
    if len(ids) != len(set(ids)):
        dup = {i for i in ids if ids.count(i) > 1}
        raise ValueError(f"doc_id 冲突: {dup}")
    return docs
