"""核心数据结构。"""
from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field


@dataclass
class DocRecord:
    """一篇归一化后的文档（四种来源统一成这个形状）。"""

    doc_id: str            # 全局唯一：doubao 用 d001；其余用 <source>:<hash>
    source: str            # doubao | obsidian | resources | internship
    title: str
    category: str          # 一级分类/目录
    path: str              # 原始文件绝对路径（找不到文件的语料可留空）
    url: str               # 可跳转链接（手机站锚点 / obsidian:// / file:///）
    text: str              # 用于分块检索的正文
    updated_at: str = ""

    def content_hash(self) -> str:
        norm = re.sub(r"\s+", " ", self.text.strip())
        return hashlib.sha1(f"{self.title}|{norm}".encode("utf-8")).hexdigest()

    def meta_hash(self) -> str:
        """索引元数据指纹：标题/分类/路径/URL/时间变更不触发重嵌，只更新元数据行。"""
        norm = "|".join([self.title, self.category, self.path, self.url, self.updated_at])
        return hashlib.sha1(norm.encode("utf-8")).hexdigest()


@dataclass
class Chunk:
    chunk_id: str          # "<doc_id>::<order>"
    doc_id: str
    order: int
    text: str
    # 冗余文档元数据，检索命中后直接拼引用，不再回查
    doc_title: str = ""
    source: str = ""
    category: str = ""
    path: str = ""
    url: str = ""


@dataclass
class SearchHit:
    chunk_id: str
    doc_id: str
    doc_title: str
    source: str
    category: str
    url: str
    path: str
    text: str
    snippet: str = ""      # 命中词高亮窗口
    parent: str = ""       # small-to-big：命中块向外扩展的上下文窗口
    score: float = 0.0
    weight: float = 1.0    # 信噪比权重（来源权重 × 路径惩罚，<1 即被降权）
    channels: list[str] = field(default_factory=list)  # bm25 / vector / rerank
    channel_scores: dict = field(default_factory=dict)  # 每路原始分，检索透明化


@dataclass
class Citation:
    n: int
    doc_id: str
    title: str
    source: str
    url: str
    path: str


SOURCE_LABELS = {
    "doubao": "豆包知识库",
    "obsidian": "Obsidian 笔记",
    "resources": "个人资源库",
    "internship": "找实习资料",
}
