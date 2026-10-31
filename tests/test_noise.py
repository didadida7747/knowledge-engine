"""信噪比治理三层机制的行为验证：L2 路径先验、L3 语域泛化、MMR 反霸榜。

独立复盘的结论：94% 的块来自 Obsidian 聊天转写，会淹没策划过的知识文档。
"""
from knowledge_engine.chunker import chunk_doc
from knowledge_engine.config import Settings
from knowledge_engine.engine import Engine
from knowledge_engine.indexer import _embed_rows, chunk_params
from knowledge_engine.schemas import DocRecord
from knowledge_engine.store import ChunkRow

CURATED = DocRecord(
    doc_id="d900", source="doubao", title="幽门螺杆菌：症状与根治方案",
    category="健康与用药知识库", path=r"E:\ai资料(豆包)\11_健康与用药知识库\hp.md",
    url="http://site#/doc/d900", updated_at="",
    text="幽门螺杆菌感染的典型症状是胃痛、反酸与口臭。"
         "根治方案是四联疗法，疗程 14 天，停药一个月后复查呼气试验。",
)
# 转写放在【普通路径】（无 glob 命中）——逼出语域打分的泛化能力
TRANSCRIPT = DocRecord(
    doc_id="obs:trans", source="obsidian", title="2026-10-05_健康知识库整理_session_",
    category="工作流",
    path=r"D:\vault\随手笔记\健康整理.md",
    url="obsidian://open?vault=new&file=x", updated_at="",
    text="用户：帮我整理一下幽门螺杆菌的资料。\n"
         "助手：好的，幽门螺杆菌的根治方案是四联疗法。\n"
         "用户：幽门螺杆菌复查什么时候？\n"
         "助手：幽门螺杆菌停药一个月后复查，我帮你看一下提醒。\n"
         "2026-10-05 14:30 用户：幽门螺杆菌相关资料整理好了吗",
)


def _engine_with(tmp_path, docs, **overrides) -> Engine:
    s = Settings(
        store_dir=tmp_path / "store", embedding_provider="dummy", enabled_sources=[],
        enable_rerank=False, chunk_size=120, chunk_overlap=20, min_chunk_chars=20,
        retrieve_top_k=10, final_top_k=6, path_penalties=overrides.pop("path_penalties", []),
        enable_register=overrides.pop("enable_register", False),
        mmr_lambda=overrides.pop("mmr_lambda", 1.0),
        title_boost=overrides.pop("title_boost", 1.0),  # 默认关：单机制测试互不干扰
        **overrides,
    )
    e = Engine(settings=s, with_reranker=False)
    rows = []
    for d in docs:
        pieces = chunk_doc(d, chunk_params(s))
        cids = [(f"{d.doc_id}::{i:04d}", t) for i, t in enumerate(pieces)]
        e.store.write_doc(d, d.content_hash(), cids)
        rows.extend(
            ChunkRow(chunk_id=cid, doc_id=d.doc_id, seq=i, text=t, tokens=[],
                     doc_title=d.title, source=d.source, category=d.category,
                     path=d.path, url=d.url)
            for i, (cid, t) in enumerate(cids)
        )
    _embed_rows(rows, e.chroma, e.embedder, batch=8)
    e.reload()
    return e


def test_register_score_distinguishes_dialogue_from_exposition():
    from knowledge_engine.quality import register_score

    dialogue = "用户：帮我整理一下幽门螺杆菌资料。\n助手：好的，帮你看一下。\n用户：谢谢"
    knowledge = "幽门螺杆菌是定植于胃黏膜的细菌，与慢性胃炎、消化性溃疡相关。根治采用四联疗法。"
    assert register_score(dialogue) > 0.5, "对话转录应得高语域分"
    assert register_score(knowledge) < 0.2, "知识文档应得低语域分"


def test_register_generalizes_beyond_path_globs(tmp_path):
    """关键泛化验证：转写在普通路径（无 glob 命中），语域打分仍降权它。"""
    e = _engine_with(tmp_path, [CURATED, TRANSCRIPT], enable_register=True)
    hits = e.search("幽门螺杆菌 根治方案", k=2, mode="hybrid")
    assert hits[0].doc_id == "d900", "语域打分应让策划文档第一"
    trans = next(h for h in hits if h.doc_id == "obs:trans")
    assert trans.weight < 0.7, f"对话转录应被语域降权，实际 weight={trans.weight}"
    assert hits[0].weight > trans.weight


def test_mmr_breaks_same_doc_flood(tmp_path):
    """MMR：单篇高相似块不再霸占 top-N，结果分散到不同文档。"""
    noisy = DocRecord(doc_id="d:noisy", source="doubao", title="幽门螺杆菌合集", category="健康",
                      path="E:/x/hp.md", url="", updated_at="",
                      text="幽门螺杆菌四联疗法。" * 80)
    doc_a = DocRecord(doc_id="d:sym", source="doubao", title="幽门螺杆菌的症状", category="健康",
                      path="E:/x/sym.md", url="", updated_at="",
                      text="幽门螺杆菌的症状表现：胃痛、反酸、腹胀与口臭。")
    doc_b = DocRecord(doc_id="d:re", source="doubao", title="幽门螺杆菌复查", category="健康",
                      path="E:/x/re.md", url="", updated_at="",
                      text="幽门螺杆菌复查用碳 13/14 呼气试验，停药一个月后做。")

    # MMR 关闭：noisy 篇霸占 top-3
    e_off = _engine_with(tmp_path / "off", [noisy, doc_a, doc_b], mmr_lambda=1.0)
    off = e_off.search("幽门螺杆菌", k=3, mode="hybrid")
    assert len({h.doc_id for h in off[:3]}) == 1, "无 MMR 时单篇应霸榜"

    # MMR 开启：top-3 分散到三篇
    e_on = _engine_with(tmp_path / "on", [noisy, doc_a, doc_b], mmr_lambda=0.5)
    on = e_on.search("幽门螺杆菌", k=3, mode="hybrid")
    assert len({h.doc_id for h in on[:3]}) == 3, "MMR 应打散单篇霸榜"


def test_title_channel_rescues_from_transcript_flood(tmp_path):
    """标题通道（第三路）：调研转录 tf 碾压文档本身时，按标题找文档仍能命中。"""
    curated = DocRecord(doc_id="d106", source="doubao", title="OpenAI 最新模型家族调研（原始资料）",
                        category="前沿科技雷达", path="E:/x/openai.md", url="", updated_at="",
                        text="OpenAI 模型家族概览：GPT 系列与 o 系列的定位差异。")
    transcript = DocRecord(doc_id="obs:research", source="obsidian", title="2026-10-09_调研会话_session_",
                           category="工作流",
                           path=r"D:\vault\随手笔记\调研.md", url="", updated_at="",
                           text="你是调研员。请用 WebSearch 调研 OpenAI 最新模型家族。"
                                "OpenAI 最新模型家族调研任务：OpenAI 最新模型家族调研要点。" * 10)
    # 标题通道开：策划文档必须进前 2（转录会话的标题本身也含查询词，排第 1 属合理双命中）
    e_on = _engine_with(tmp_path / "on", [curated, transcript], title_boost=1.5)
    hits = e_on.search("OpenAI 最新模型家族调研", k=2, mode="hybrid")
    top2 = {h.doc_id for h in hits[:2]}
    assert "d106" in top2, "标题命中应把策划文档带进前 2"
    d106_hit = next(h for h in hits if h.doc_id == "d106")
    assert "title" in d106_hit.channels

    # 标题通道关：tf 碾压下转录霸榜（证明通道确实在起作用）
    e_off = _engine_with(tmp_path / "off", [curated, transcript], title_boost=1.0)
    top_off = e_off.search("OpenAI 最新模型家族调研", k=1, mode="hybrid")[0]
    assert top_off.doc_id == "obs:research"


def test_source_weights_apply(tmp_path):
    e = _engine_with(tmp_path, [CURATED, TRANSCRIPT], path_penalties=[],
                     enable_register=False)
    e.s.source_weights = {"obsidian": 0.1}
    hits = e.search("幽门螺杆菌 根治方案", k=5, mode="hybrid")
    by_doc = {h.doc_id: h for h in hits}
    assert by_doc["d900"].weight == 1.0
    assert by_doc["obs:trans"].weight == 0.1
