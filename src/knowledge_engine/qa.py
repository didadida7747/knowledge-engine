"""问答生成：检索到的证据 → 带编号引用的回答（OpenAI 兼容接口）。

三个可选增强：
- 句级证据压缩（LangChain contextual compression 思路）：parent 窗口很长时，
  按查询词重叠度抽取句子再喂 LLM，省 token 且噪声更少；
- 多轮对话：历史参与 prompt；
- 独立问题改写（Conversational Retrieval 思路）："它怎么办？"根据历史改写成独立检索问题。
所有 LLM 调用支持注入 httpx transport，便于离线测试。
"""
from __future__ import annotations

import json
import logging
import re

import httpx

from .bm25 import tokenize
from .schemas import SOURCE_LABELS, Citation, SearchHit

log = logging.getLogger(__name__)

SYSTEM_PROMPT = """你是用户个人知识库的问答助手。只根据提供的资料回答问题：
1. 每个来自资料的事实后面标注引用编号，如 [1]、[2]，编号对应资料前的序号。
2. 资料不足以回答时，明确说"资料中没有找到"，不要编造。
3. 用简体中文回答，简洁分点。"""

ANSWER_TMPL = """请根据以下资料回答问题。

## 资料
{context}

## 问题
{question}
"""

HISTORY_TMPL = """

## 对话历史（供理解指代，不要重复回答）
{history}
"""

REWRITE_PROMPT = """根据对话历史，把用户的最新问题改写成一个独立、完整、适合知识库检索的问题。
只输出改写后的问题本身，不要解释；若最新问题已经独立完整，原样输出。

## 对话历史
{history}

## 最新问题
{question}"""

_SENT_SPLIT = re.compile(r"(?<=[。！？!?\n])")


def _cited_numbers(answer: str, n_total: int) -> list[int]:
    nums = {int(m) for m in re.findall(r"\[(\d{1,2})\]", answer) if 1 <= int(m) <= n_total}
    return sorted(nums)


def compress_sentences(text: str, query_tokens: list[str], max_chars: int) -> str:
    """抽取式压缩：按查询词重叠度保留句子，保序。零重叠时退回原文截断。"""
    sents = [s for s in _SENT_SPLIT.split(text) if s.strip()]
    if len(text) <= max_chars or len(sents) <= 1:
        return text
    qset = {t for t in query_tokens if len(t) > 1}
    scored = sorted(
        ((i, s, len(set(tokenize(s)) & qset)) for i, s in enumerate(sents) if i > 0),
        key=lambda x: (-x[2], x[0]),
    )
    first = sents[0]
    chosen = {0}
    budget = max_chars - len(first)
    for i, s, overlap in scored:
        if budget <= 0:
            break
        if overlap == 0:
            continue  # 压缩模式下无证据价值的句子直接丢
        if len(s) <= budget:
            chosen.add(i)
            budget -= len(s)
    result = "".join(sents[i] for i in sorted(chosen)).strip()
    # 只捞到首句说明查询词与正文完全脱节（打分失效），退回原文截断
    return result if len(chosen) > 1 else text[:max_chars]


def build_context(hits: list[SearchHit], max_chars: int, query_tokens: list[str] | None = None,
                  compress: bool = False) -> tuple[str, list[Citation]]:
    """拼接带编号的证据块，超长截断；返回 (context, citations)。

    small-to-big：命中块若带 parent 窗口（相邻块扩展）则优先用 parent，
    让 LLM 看到完整上下文，而检索精度仍由小块保证。
    compress=True 时先做句级抽取压缩（每块预算 = 总预算均摊）。
    """
    parts, citations = [], []
    used = 0
    per_block = max(500, max_chars // max(len(hits), 1))
    for i, h in enumerate(hits, 1):
        raw = (h.parent or h.text).strip()
        block = compress_sentences(raw, query_tokens or [], per_block) \
            if (compress and query_tokens) else raw
        if used + len(block) > max_chars:
            block = block[: max(0, max_chars - used)]
            if len(block) < 40:
                break
        used += len(block)
        parts.append(f"[{i}] 《{h.doc_title}》（{SOURCE_LABELS.get(h.source, h.source)}）\n{block}")
        citations.append(Citation(n=i, doc_id=h.doc_id, title=h.doc_title,
                                  source=h.source, url=h.url, path=h.path))
        if used >= max_chars:
            break
    return "\n\n".join(parts), citations


def _user_content(question: str, context: str, history: list[tuple[str, str]] | None) -> str:
    content = ANSWER_TMPL.format(context=context, question=question)
    if history:
        hist_text = "\n".join(f"用户: {q}\n助手: {a[:300]}" for q, a in history[-2:])
        content += HISTORY_TMPL.format(history=hist_text)
    return content


def rewrite_standalone(question: str, history: list[tuple[str, str]], base_url: str,
                       api_key: str, model: str, transport: httpx.BaseTransport | None = None) -> str:
    """多轮指代消解：根据历史把追问改写成独立检索问题。失败时退回原问题。"""
    if not history:
        return question
    hist_text = "\n".join(f"用户: {q}\n助手: {a[:300]}" for q, a in history[-2:])
    try:
        with httpx.Client(base_url=base_url.rstrip("/"), timeout=30, transport=transport) as client:
            resp = client.post(
                "/chat/completions", headers={"Authorization": f"Bearer {api_key}"},
                json={"model": model, "temperature": 0, "messages": [
                    {"role": "user", "content": REWRITE_PROMPT.format(
                        history=hist_text, question=question)},
                ]},
            )
            resp.raise_for_status()
            out = resp.json()["choices"][0]["message"]["content"].strip().strip('"')
            return out or question
    except Exception as e:
        log.warning("问题改写失败，使用原问题: %s", e)
        return question


def ask_llm(question: str, hits: list[SearchHit], base_url: str, api_key: str,
            model: str, max_context_chars: int = 6000, temperature: float = 0.2,
            history: list[tuple[str, str]] | None = None, compress: bool = False,
            transport: httpx.BaseTransport | None = None) -> dict:
    from .bm25 import tokenize

    context, citations = build_context(
        hits, max_context_chars,
        query_tokens=tokenize(question), compress=compress,
    )
    if not context.strip():
        return {"answer": "资料库中没有检索到与问题相关的内容。", "citations": [], "mode": "no-evidence"}

    payload = {
        "model": model,
        "temperature": temperature,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": _user_content(question, context, history)},
        ],
    }
    with httpx.Client(base_url=base_url.rstrip("/"), timeout=120, transport=transport) as client:
        resp = client.post("/chat/completions",
                           headers={"Authorization": f"Bearer {api_key}"}, json=payload)
    resp.raise_for_status()
    answer = resp.json()["choices"][0]["message"]["content"].strip()

    # 引用完整性：模型未标注有效编号时诚实置为 missing，不得伪造"全量引用"
    used = _cited_numbers(answer, len(citations))
    if used:
        kept, status = [c for c in citations if c.n in used], "ok"
    else:
        kept, status = [], "missing"
    return {"answer": answer, "citations": [c.__dict__ for c in kept],
            "citation_status": status, "mode": "llm"}


def stream_ask_events(question: str, hits: list[SearchHit], base_url: str, api_key: str,
                      model: str, max_context_chars: int = 6000, temperature: float = 0.2,
                      history: list[tuple[str, str]] | None = None, compress: bool = False,
                      transport: httpx.BaseTransport | None = None):
    """SSE 事件流生成器：evidence → delta* → done。

    与 ask_llm 共用同一提示词与引用过滤逻辑，只是改为流式透传。
    """
    from .bm25 import tokenize

    context, citations = build_context(
        hits, max_context_chars, query_tokens=tokenize(question), compress=compress,
    )
    yield {"event": "evidence", "data": [
        {"n": c.n, "doc_id": c.doc_id, "title": c.title, "source": c.source,
         "url": c.url, "path": c.path}
        for c in citations
    ]}
    if not context.strip():
        yield {"event": "done", "data": {
            "mode": "no-evidence", "answer": "资料库中没有检索到与问题相关的内容。",
            "citations": [],
        }}
        return

    payload = {
        "model": model, "temperature": temperature, "stream": True,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": _user_content(question, context, history)},
        ],
    }
    parts: list[str] = []
    with httpx.Client(base_url=base_url.rstrip("/"), timeout=120, transport=transport) as client:
        with client.stream("POST", "/chat/completions",
                           headers={"Authorization": f"Bearer {api_key}"},
                           json=payload) as resp:
            resp.raise_for_status()
            for line in resp.iter_lines():
                if not line.startswith("data:"):
                    continue
                chunk = line[5:].strip()
                if chunk == "[DONE]":
                    break
                try:
                    delta = json.loads(chunk)["choices"][0].get("delta", {})
                except Exception:
                    continue
                piece = delta.get("content")
                if piece:
                    parts.append(piece)
                    yield {"event": "delta", "data": piece}

    answer = "".join(parts).strip()
    # 引用完整性：未标注有效编号时诚实置为 missing，不得伪造"全量引用"
    used = _cited_numbers(answer, len(citations))
    if used:
        kept, status = [c for c in citations if c.n in used], "ok"
    else:
        kept, status = [], "missing"
    yield {"event": "done", "data": {
        "mode": "llm", "answer": answer, "citations": [c.__dict__ for c in kept],
        "citation_status": status,
    }}
