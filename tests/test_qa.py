"""qa 层单测：句级压缩、指代改写、引用过滤——全部走 MockTransport，不联网。"""
import httpx
import pytest

from knowledge_engine.bm25 import tokenize
from knowledge_engine.qa import ask_llm, build_context, compress_sentences, rewrite_standalone
from knowledge_engine.schemas import SearchHit

# 查询词表走真实分词器（与生产路径一致）
TOKENS = tokenize("数据备份 3-2-1 方案")


def _hit(text, doc_id="d001", title="备份方案"):
    return SearchHit(chunk_id=f"{doc_id}::0000", doc_id=doc_id, doc_title=title,
                     source="doubao", category="安全", url=f"http://x#/doc/{doc_id}",
                     path="", text=text, snippet="")


def _mock_client(handler):
    return httpx.MockTransport(handler)


def test_compress_keeps_relevant_sentences_in_order():
    filler = "此外还有许多别的无关内容填充篇幅。" * 15
    text = ("数据备份是数字资产的最后防线。"
            "今天天气不错适合出门散步。"
            "3-2-1 原则要求三份备份、两种介质、一份异地。"
            + filler +
            "备份完成后要定期演练恢复流程。")
    out = compress_sentences(text, TOKENS, max_chars=200)
    assert len(out) <= 260, "压缩后应显著短于原文"
    assert "3-2-1 原则" in out and "恢复流程" in out, "相关句应保留"
    assert "天气" not in out, "无关句应被剔除"


def test_compress_zero_overlap_falls_back_to_truncation():
    text = "完全无关的句子。" * 50
    out = compress_sentences(text, TOKENS, max_chars=100)
    assert out == text[:100], "零重叠时应退回原文截断"


def test_build_context_uses_parent_and_compress():
    long_parent = "数据备份 3-2-1 是核心原则。" + "无关填充内容。" * 60
    hits = [_hit(long_parent)]
    ctx, cites = build_context(hits, max_chars=800, query_tokens=TOKENS, compress=True)
    assert len(ctx) < 900
    assert "[1]" in ctx and cites[0].doc_id == "d001"


def test_rewrite_standalone_with_history():
    def handler(request: httpx.Request) -> httpx.Response:
        body = request.read().decode("utf-8")
        assert "对话历史" in body and "幽门螺杆菌" in body and "它怎么治疗" in body
        return httpx.Response(200, json={
            "choices": [{"message": {"content": "\"幽门螺杆菌感染的治疗方案是什么\""}}]})

    out = rewrite_standalone("它怎么治疗", [("肠胃不舒服怎么回事", "可能与幽门螺杆菌有关")],
                             "http://mock", "sk-x", "test-model",
                             transport=_mock_client(handler))
    assert out == "幽门螺杆菌感染的治疗方案是什么"


def test_rewrite_failure_falls_back_to_original():
    def handler(request):
        return httpx.Response(500)

    out = rewrite_standalone("原问题", [("q", "a")], "http://mock", "k", "m",
                             transport=_mock_client(handler))
    assert out == "原问题"


def test_ask_llm_filters_citations():
    def handler(request):
        return httpx.Response(200, json={
            "choices": [{"message": {"content": "按 3-2-1 原则执行 [2]，异地副本必须有 [1]。"}}]})

    hits = [_hit("内容甲", doc_id="d001", title="甲"), _hit("内容乙", doc_id="d002", title="乙")]
    result = ask_llm("备份方案", hits, "http://mock", "k", "m", transport=_mock_client(handler))
    assert result["mode"] == "llm"
    assert [c["n"] for c in result["citations"]] == [1, 2]
    assert result["citations"][0]["doc_id"] == "d001"  # 模型答案里的 [1] 指向第一块
    assert result["citations"][1]["doc_id"] == "d002"
