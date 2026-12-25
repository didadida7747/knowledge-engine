"""标题感知 + 滑动窗口的中英混合分块器。

策略：先按 Markdown 标题切成 section，section 顺序打包到 chunk_size；
超长 section 用带 overlap 的滑动窗口，窗口边界优先落在句末（。！？.!?\n）。

v2（标题上下文头）：每个块前缀「文档标题｜小节标题」——标题即内容的查询
（如"数据备份 3-2-1 方案"）此前在纯正文索引里搜不到，被引用了标题的转录打败。
CHUNKER_VERSION 进入索引指纹：分块代码变更必须触发重嵌，否则新旧块混存。
"""
from __future__ import annotations

import re
from dataclasses import dataclass

from .schemas import DocRecord

CHUNKER_VERSION = "v2-title-header"

_HEADING = re.compile(r"^(#{1,6})[ \t]+([^\n]*)", re.M)
_SENT_END = "。！？!?\n"


@dataclass
class ChunkParams:
    size: int
    overlap: int
    min_chars: int
    max_per_doc: int

    def __post_init__(self) -> None:
        if self.size <= 0:
            raise ValueError(f"ChunkParams.size 必须 > 0，实际={self.size}")
        if self.overlap < 0 or self.overlap >= self.size:
            raise ValueError(
                f"ChunkParams.overlap 必须满足 0 <= overlap < size，"
                f"实际 overlap={self.overlap}, size={self.size}"
            )
        if self.min_chars < 0:
            raise ValueError(f"ChunkParams.min_chars 必须 >= 0，实际={self.min_chars}")
        if self.max_per_doc <= 0:
            raise ValueError(f"ChunkParams.max_per_doc 必须 > 0，实际={self.max_per_doc}")

    def fingerprint(self) -> str:
        return f"{self.size}-{self.overlap}-{self.min_chars}-{self.max_per_doc}"


def _split_sections(text: str) -> list[tuple[str, str]]:
    """返回 [(小标题, 该节正文（不含标题行）)]；无标题的文档整体作为一节。"""
    if not text or not text.strip():
        return []
    marks = [(m.start(), m.end(), (m.group(2) or "").strip()) for m in _HEADING.finditer(text)]
    if not marks:
        return [("", text.strip())]
    sections: list[tuple[str, str]] = []
    first = text[: marks[0][0]].strip()
    if first:
        sections.append(("", first))
    for i, (_start, end, title) in enumerate(marks):
        nxt = marks[i + 1][0] if i + 1 < len(marks) else len(text)
        body = text[end:nxt].strip()
        if body:  # 空标题节不产出纯标题废块
            sections.append((title, body))
    return sections


def _window(sentence: str, size: int, overlap: int) -> list[str]:
    text = sentence.strip()
    if not text:
        return []
    size = max(1, size)
    overlap = max(0, min(overlap, size - 1))
    if len(text) <= size:
        return [text]
    out: list[str] = []
    i = 0
    n = len(text)
    while i < n:
        j = min(i + size, n)
        cut = -1
        if j < n:
            # 在 [i+size*0.6, j] 里找最后一个句末，避免硬切断句
            for k in range(j, i + int(size * 0.6), -1):
                if text[k - 1] in _SENT_END:
                    cut = k
                    break
            if cut > i:
                j = cut
        piece = text[i:j].strip().lstrip("。！？.!?；;，,")
        if piece:
            out.append(piece)
        if j >= n:
            break
        i = max(j - overlap, i + 1)
    return out


def chunk_doc(doc: DocRecord, params: ChunkParams) -> list[str]:
    """返回按顺序排列的块文本列表。"""
    buf: list[str] = []
    buf_len = 0
    chunks: list[str] = []

    def flush() -> None:
        nonlocal buf, buf_len
        if buf:
            chunks.append("\n".join(buf).strip())
        buf, buf_len = [], 0

    for head, body in _split_sections(doc.text):
        prefix = "｜".join(x for x in (doc.title, head) if x)
        for raw_piece in _window(body, params.size, params.overlap):
            # 上下文头：文档标题 + 小节标题锚点。长节滑窗后每个窗口都保留归属，
            # 标题进块文本使"标题即内容"的查询可被 BM25/向量命中
            piece = f"{prefix}\n{raw_piece}".strip() if prefix else raw_piece
            if buf_len + len(piece) <= params.size or buf_len < params.min_chars:
                buf.append(piece)
                buf_len += len(piece) + 1
            else:
                flush()
                buf, buf_len = [piece], len(piece)
            if buf_len >= params.size:
                flush()
            if len(chunks) >= params.max_per_doc:
                break
        if len(chunks) >= params.max_per_doc:
            break

    flush()
    # 过短的尾块并入前一块
    merged: list[str] = []
    for c in chunks:
        if len(c) < params.min_chars and merged:
            merged[-1] = merged[-1] + "\n" + c
        else:
            merged.append(c)
    return merged[: params.max_per_doc]
