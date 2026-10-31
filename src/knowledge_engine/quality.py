"""内容质量信号：语域打分（register scoring）。

独立复盘发现：聊天转写的关键词密度天然高，两路检索都占便宜。
路径 glob 是便宜的先验，但不泛化——新建一个转写目录就失效。
语域打分从**文本本身**识别"过程性对话"特征，是泛化解：
- 对话标记行密度（用户:/助手:/session 标记/时间戳）
- 人称与指令词密度（我/你/帮我/转写/复盘…每千字）
- 会话文件指纹（_session_、sess_<hex>）
得分 ∈ [0,1]，越高越像转录，检索时按 alpha 降权。
"""
from __future__ import annotations

import re

_MARKER_LINE = re.compile(
    r"用户[:：]|助手[:：]|assistant[:：]|user[:：]|_session_|sess_[0-9a-f]{6,}"
    r"|\d{4}-\d{2}-\d{2}[ T]\d{1,2}:\d{2}|^#?️?工具结果|^system-reminder"
    r"|^任务[:：]|^角色[:：]|^你是.{0,16}(专家|助手|研究员|规划|整理|调研|撰写|搜集)"
    r"|^请先|^请按|^请用|^请输出|^请整理|^今天.{0,4}是\d{4}",
    re.I | re.M,
)
_PRONOUN = re.compile(
    r"[我你]们?|帮我|问你|问我|看一下|截[图屏]|转写|复盘|提示词|跑一下|执行"
    r"|任务[:：]|角色[:：]|请先|请按|请用|请输出|请整理|时区|派给|任务书|子代理|父会话"
)
_SESSION_FINGERPRINT = re.compile(
    r"_session_|sess_[0-9a-f]{6,}|子代理|_标注/深读|父会话|任务书|brief 汇总"
    r"|标注摘要批次|用户侧深读|深读评估"
)


def register_score(text: str) -> float:
    """对话语域得分 ∈ [0,1]；0=陈述性知识文档，1=纯过程性对话转录。"""
    if not text:
        return 0.0
    lines = [ln for ln in text.split("\n") if ln.strip()]
    feat_marker = (sum(1 for ln in lines if _MARKER_LINE.search(ln)) / len(lines)) if lines else 0.0
    feat_pronoun = min(len(_PRONOUN.findall(text)) / max(len(text), 1) * 500 / 10.0, 1.0)
    feat_session = 1.0 if _SESSION_FINGERPRINT.search(text) else 0.0
    return min(0.5 * feat_marker + 0.3 * feat_pronoun + 0.2 * feat_session, 1.0)
