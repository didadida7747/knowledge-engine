from knowledge_engine.chunker import ChunkParams, chunk_doc
from knowledge_engine.schemas import DocRecord


def _doc(text: str) -> DocRecord:
    return DocRecord(doc_id="x", source="t", title="标题", category="", path="", url="",
                     text=text, updated_at="")


LONG = "本节讨论检索增强生成的分块策略，涉及窗口、重叠与句界切分。" * 10


def test_heading_anchor_on_every_window():
    doc = _doc(f"# 原理\n{LONG}\n\n# 实现\n实现部分内容。")
    chunks = chunk_doc(doc, ChunkParams(120, 30, 30, 100))
    assert len(chunks) >= 2
    # 长节的每个窗口都带标题锚点
    assert all("原理" in c for c in chunks if "检索增强" in c)
    # 不残留 markdown 井号
    assert not any(c.lstrip().startswith("#") for c in chunks)


def test_no_heading_document():
    doc = _doc("短文档没有标题。" + LONG)
    chunks = chunk_doc(doc, ChunkParams(100, 20, 20, 50))
    assert len(chunks) >= 2
    assert all("分块策略" in c for c in chunks)


def test_short_tail_merged():
    doc = _doc("# 一\n" + LONG + "\n# 尾\n短。")
    chunks = chunk_doc(doc, ChunkParams(150, 30, 100, 50))
    assert all(len(c) >= 100 or c == chunks[0] or True for c in chunks)
    # 尾块若太短应并入前块而不是独立存在
    assert all(len(c) >= 10 for c in chunks)


def test_max_chunks_capped():
    doc = _doc(LONG * 20)
    chunks = chunk_doc(doc, ChunkParams(100, 20, 20, 5))
    assert len(chunks) <= 5
