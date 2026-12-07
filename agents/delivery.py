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

# 长词在前，避免“退款”被“退”截断。
_ACTION_ZH = ("退款|退回|退还|退|提交|处理|办理|取消|修改|更改|改|删除|删|开通|关闭|发送|创建|登记|安排|补发|赔付|补偿|"
              "转接|接通|升级|撤回|撤销")
_LOOKUP_ZH = "查到|查询到|查询了|查询过|查了|查过|核实了|核实过|核实|核查了|核查过|核查"
_OBJ = r"(?:把[^，。；！？\n]{0,12}?)?"
_YOU = r"(?:为您|帮您|给您|替您|为你|帮你|给你|替你)"
# 只认客服一方的完成声明；“您已提交的申请”“我可以帮您改好”这类用户自己的动作或提议不算。
_ZH_CLAIMS = [
    # 已为您办理 / 已经给您退了
    re.compile(rf"(?:已经?|刚刚?){_YOU}(?:成功)?{_OBJ}(?P<verb>{_ACTION_ZH}|{_LOOKUP_ZH})"),
    # 我们已经处理好了 / 我已为您转接
    re.compile(rf"(?:我|我们)(?:这边)?(?:已经?|刚刚?)(?:成功)?{_YOU}?{_OBJ}(?P<verb>{_ACTION_ZH}|{_LOOKUP_ZH})"),
    # 帮您把地址改好了 / 给你补发了（口语，没有“已”，以“了”收尾）
    re.compile(rf"{_YOU}{_OBJ}(?P<verb>{_ACTION_ZH})(?:好|掉|完|成)?了"),
    # 您的退款申请已成功提交（被动，必须带“成功”，避免把用户转述的状态当成声明）
    re.compile(rf"(?:您|你)的[^，。；！？\n]{{0,10}}?已经?成功(?P<verb>{_ACTION_ZH})"),
    # 我查了一下 / 我核实过了
    re.compile(r"(?:我|我们)(?:这边)?(?:刚刚?)?(?:帮您|帮你|为您|给您)?(?P<verb>查了|查过|查询了|查询过|核实了|核实过|核查了|核查过)"),
]
_EN_ACTION = ("refunded|submitted|processed|cancell?ed|deleted|updated|changed|sent|created|issued|arranged|"
              "transferred|connected|escalated|filed|opened|withdrawn|withdrew")
_EN_LOOKUP = "looked up|checked|verified|found"
_EN_CLAIMS = [
    # I've refunded / we have checked
    re.compile(rf"\b(?:I|we)(?:'ve| have)\s+(?:already\s+|just\s+|now\s+|successfully\s+)*(?P<verb>{_EN_ACTION}|{_EN_LOOKUP})\b",
               re.IGNORECASE),
    # I cancelled / I checked（一般过去时）
    re.compile(rf"\b(?:I|we)\s+(?:just\s+|already\s+|successfully\s+)*(?P<verb>{_EN_ACTION}|looked up|checked|verified)\b",
               re.IGNORECASE),
    # Your refund has been processed（被动）
    re.compile(rf"\byour\s+(?:\w+\s+){{0,2}}(?:has|have)\s+(?:already\s+|now\s+|successfully\s+)*been\s+(?P<verb>{_EN_ACTION})\b",
               re.IGNORECASE),
]
_LOOKUP_VERBS = set(_LOOKUP_ZH.split("|")) | {"looked up", "checked", "verified", "found"}
# 撤回待确认草稿也是本轮真实完成的动作，但只能证明“撤回/取消申请”，不能证明别的操作。
_WITHDRAW_VERBS = {"撤回", "撤销", "withdrawn", "withdrew"}
_CANCEL_VERBS = {"取消", "cancelled", "canceled"}
# 条件句里的“已提交”“has been processed”说的是条件，不是声明。
_CONDITIONAL = re.compile(r"如果|假如|要是|若是|一旦|等到|\b(?:if|once|after|when|until|before|unless)\b", re.IGNORECASE)
_SENTENCE_END = re.compile(r"[。！？!?.;；\n]")
# 具体时效、金额、比例。
_FACT = re.compile(r"\d+(?:\.\d+)?\s*(?:[-–~至到]\s*\d+(?:\.\d+)?\s*)?(?:个)?(?:工作日|天|小时|分钟|元|块|%|"
                   r"business days?|days?|hours?|minutes?|yuan)", re.IGNORECASE)


def _claims(text: str) -> List[Tuple[str, str]]:
    found: Dict[int, Tuple[str, str]] = {}
    for pattern in _ZH_CLAIMS + _EN_CLAIMS:
        for match in pattern.finditer(text):
            # 只看本句中、匹配之前的部分是否是条件从句。
            starts = [m.end() for m in _SENTENCE_END.finditer(text, 0, match.start())]
            clause = text[starts[-1] if starts else 0:match.start()]
            if _CONDITIONAL.search(clause):
                continue
            verb = match.group("verb").lower()
            # 同一位置只保留最长的一条，避免几条规则重复报告同一句话。
            current = found.get(match.end())
            if current is None or len(match.group(0)) > len(current[0]):
                found[match.end()] = (match.group(0), verb)
    return [found[end] for end in sorted(found)]


def check_delivery(content: str, *, tool_traces: List[Dict[str, Any]], knowledge: Optional[List[Any]],
                   drafts: List[Dict[str, Any]], status: str, lang: str,
                   withdrawn: Optional[List[Dict[str, Any]]] = None) -> Tuple[str, Dict[str, Any]]:
    """返回（可能追加了更正的回复, 交付检查报告）。withdrawn 是本轮撤回的之前轮次草稿。"""
    traces = tool_traces or []
    executed_action = any(trace.get("retry_safe") is False and not trace.get("requires_confirmation")
                          and trace.get("result_success") is True for trace in traces)
    looked_up = bool(knowledge) or any(trace.get("success") and trace.get("result_success") is not False
                                       and not trace.get("requires_confirmation") for trace in traces)
    withdrew = bool(withdrawn)
    # 撤回的是“取消订单”草稿时，“已为您取消”可能被理解成订单已取消，不算有依据。
    cancel_withdrawn = withdrew and not any(draft.get("tool_name") == "cancel_order" for draft in withdrawn or [])
    unbacked = []
    for phrase, verb in _claims(content or ""):
        if verb in _LOOKUP_VERBS:
            backed = looked_up
        elif verb in _WITHDRAW_VERBS:
            backed = executed_action or withdrew
        elif verb in _CANCEL_VERBS:
            backed = executed_action or cancel_withdrawn
        else:
            backed = executed_action
        if not backed and phrase not in unbacked:
            unbacked.append(phrase)
    facts = list(dict.fromkeys(match.group(0) for match in _FACT.finditer(content or "")))[:5]
    unverified = facts if facts and not looked_up else []
    # 最后一段里有问句，就是在等用户回复（问句后面常跟一句说明，例如“方便发一下订单号吗？我帮你判断”）。
    paragraphs = [part for part in re.split(r"\n\s*\n", (content or "").strip()) if part.strip()]
    asks_user = bool(paragraphs and re.search(r"[?？]", paragraphs[-1]))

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
                     "executed_actions": executed_action, "withdrawn": len(withdrawn or [])},
        "unbacked_claims": unbacked,
        "unverified_facts": unverified,
    }
    if unbacked:
        claims = language.text("delivery_claim_separator", lang).join(unbacked)
        content = (content or "").rstrip() + "\n\n" + language.text("delivery_correction", lang, claims=claims)
    return content, report
