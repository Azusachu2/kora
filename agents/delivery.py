"""交付检查：回复发给用户前，用确定性规则核对“说的”和“做的”是否一致。

不额外调用模型，只检查三件事：
  1. 完成性声明有没有依据：回复说“已为您退款/已提交/已转接/已查到”，本轮是否真的执行或查询过；
     没有依据时在回复末尾追加更正，并记入轨迹。
  2. 具体时效、金额有没有本轮证据：没有知识库资料或成功的工具结果时，记为“未核验”（只记轨迹，不改回复，
     因为依据可能来自之前的轮次）。
  3. 目标状态：已回答、在等用户补充、等待确认，还是失败。
"""
import re
from typing import Any, Dict, List, Optional, Tuple

from core import language

_ACTION_ZH = "退款|退回|退还|提交|处理|办理|取消|修改|更改|删除|开通|关闭|发送|创建|登记|安排|补发|赔付|补偿|转接|接通|升级"
_LOOKUP_ZH = "查到|查询到|查询了|核实|核查"
# 只认客服一方的完成声明：“已为您…”“我们已经…”；“您已提交的申请”这类用户自己的动作不算。
_ZH_CLAIM = re.compile(
    rf"(?:已经?|刚刚?)(?:为您|帮您|给您|替您|为你|帮你|给你|替你)(?:成功)?(?:把[^，。；！？\n]{{0,12}}?)?(?P<verb>{_ACTION_ZH}|{_LOOKUP_ZH})"
    rf"|(?:我|我们)(?:这边)?(?:已经?|刚刚?)(?:成功)?(?:为您|帮您|给您|替您|为你|帮你)?(?:把[^，。；！？\n]{{0,12}}?)?(?P<verb2>{_ACTION_ZH}|{_LOOKUP_ZH})"
)
_EN_ACTION = ("refunded|submitted|processed|cancell?ed|deleted|updated|changed|sent|created|issued|arranged|"
              "transferred|connected|escalated|filed|opened")
_EN_LOOKUP = "looked up|checked|verified|found"
_EN_CLAIM = re.compile(rf"\b(?:I|we)(?:'ve| have)\s+(?:already\s+|just\s+|now\s+|successfully\s+)*"
                       rf"(?P<verb>{_EN_ACTION}|{_EN_LOOKUP})\b", re.IGNORECASE)
_LOOKUP_VERBS = set(_LOOKUP_ZH.split("|")) | {"looked up", "checked", "verified", "found"}
# 具体时效、金额、比例。
_FACT = re.compile(r"\d+(?:\.\d+)?\s*(?:[-–~至到]\s*\d+(?:\.\d+)?\s*)?(?:个)?(?:工作日|天|小时|分钟|元|块|%|"
                   r"business days?|days?|hours?|minutes?|yuan)", re.IGNORECASE)


def _claims(text: str) -> List[Tuple[str, str]]:
    found = []
    for match in _ZH_CLAIM.finditer(text):
        verb = match.group("verb") or match.group("verb2")
        found.append((match.group(0), verb))
    for match in _EN_CLAIM.finditer(text):
        found.append((match.group(0), match.group("verb").lower()))
    return found


def check_delivery(content: str, *, tool_traces: List[Dict[str, Any]], knowledge: Optional[List[Any]],
                   drafts: List[Dict[str, Any]], status: str, lang: str) -> Tuple[str, Dict[str, Any]]:
    """返回（可能追加了更正的回复, 交付检查报告）。"""
    traces = tool_traces or []
    executed_action = any(trace.get("retry_safe") is False and not trace.get("requires_confirmation")
                          and trace.get("result_success") is True for trace in traces)
    looked_up = bool(knowledge) or any(trace.get("success") and trace.get("result_success") is not False
                                       and not trace.get("requires_confirmation") for trace in traces)
    unbacked = []
    for phrase, verb in _claims(content or ""):
        backed = looked_up if verb in _LOOKUP_VERBS else executed_action
        if not backed and phrase not in unbacked:
            unbacked.append(phrase)
    facts = list(dict.fromkeys(match.group(0) for match in _FACT.finditer(content or "")))[:5]
    unverified = facts if facts and not looked_up else []
    asks_user = bool(re.search(r"[?？]\s*$", (content or "").strip()))

    if status == "failed":
        outcome = "failed"
    elif drafts:
        outcome = "pending_confirmation"
    elif asks_user:
        outcome = "awaiting_user"
    else:
        outcome = "answered"
    report = {
        "status": "corrected" if unbacked else ("unverified" if unverified else "ok"),
        "outcome": outcome,
        "evidence": {"knowledge": len(knowledge or []), "tool_success": sum(1 for t in traces if t.get("result_success") is True),
                     "executed_actions": executed_action},
        "unbacked_claims": unbacked,
        "unverified_facts": unverified,
    }
    if unbacked:
        claims = language.text("delivery_claim_separator", lang).join(unbacked)
        content = (content or "").rstrip() + "\n\n" + language.text("delivery_correction", lang, claims=claims)
    return content, report
