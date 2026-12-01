"""会话中的业务状态；只继承已提取的信息，不把字段齐全视为身份核验。

除业务字段外，还记录：
  goal         当前要办的事（意图、领域、起始请求），换话题或换订单时重置
  missing      办这件事还缺的关键字段，Agent 一次只问其中一个
  progress     最近几轮的处理结果（意图、状态、用到的工具、错误码、是否在等用户回复）
  last_failure 最近一次失败或工具出错的请求与错误码
"""
import re

# 只列缺了就无法继续的字段；其余信息不强制追问。
REQUIRED_FIELDS = {
    "order_status": ["order_id"],
    "logistics": ["order_id"],
    "refund": ["order_id"],
    "invoice": ["order_id"],
    "payment_issue": ["order_id"],
}
NEUTRAL_GROUPS = {"greeting", "feedback", "other", "complaint", "request", "escalation"}
PROGRESS_LIMIT = 5


def merge_state(previous, entities, intent_group, message, request_id, intent=None):
    previous = previous if isinstance(previous, dict) else {}
    domain = {"billing": "commerce", "query": "commerce"}.get(intent_group, intent_group)
    neutral = domain in NEUTRAL_GROUPS
    old = previous.get("entities", {})
    sources = previous.get("sources", {})
    old = old if isinstance(old, dict) else {}
    sources = sources if isinstance(sources, dict) else {}
    changed_order = bool(entities.get("order_id") and old.get("order_id") and entities["order_id"] != old["order_id"])
    new_task = bool(re.search(r"(?:换个|新的|另一个)(?:问题|订单)|另一笔订单", message))
    if neutral:
        domain = ("commerce" if entities.get("order_id") else "general") if new_task else previous.get("domain", "commerce" if entities.get("order_id") else "general")
    keep = not changed_order and not new_task and (neutral or domain == previous.get("domain"))
    merged = {key: list(value) for key, value in old.items() if isinstance(value, list)} if keep else {}
    origins = dict(sources) if keep else {}
    for key, value in entities.items():
        if value:
            merged[key] = list(value)
            origins[key] = request_id
        else:
            merged.setdefault(key, [])

    # 目标：有明确业务意图时建立或细化；寒暄、表扬等中性消息沿用原目标。
    previous_goal = previous.get("goal") if keep and isinstance(previous.get("goal"), dict) else None
    if intent and not neutral:
        goal = {"intent": intent, "domain": domain,
                "since": previous_goal["since"] if previous_goal else request_id,
                "summary": (previous_goal or {}).get("summary") or (message or "")[:80]}
    else:
        goal = previous_goal
    missing = [field for field in REQUIRED_FIELDS.get((goal or {}).get("intent"), []) if not merged.get(field)]
    progress = [item for item in previous.get("progress", []) if isinstance(item, dict)] if keep else []
    state = {"domain": domain, "entities": merged, "sources": origins,
             "goal": goal, "missing": missing, "progress": progress[-PROGRESS_LIMIT:]}
    if keep and isinstance(previous.get("last_failure"), dict):
        state["last_failure"] = previous["last_failure"]
    return state


def record_turn(state, request_id, *, intent, status, tool_traces, delivery=None):
    """把本轮处理结果写进状态：最近几轮进展，以及出错时的失败记录。"""
    if not isinstance(state, dict):
        return state
    errors = [trace.get("error_code") for trace in tool_traces or [] if trace.get("error_code")]
    delivery = delivery or {}
    entry = {
        "request_id": request_id,
        "intent": intent,
        "status": status,
        "tools": list(dict.fromkeys(trace.get("tool_name") for trace in tool_traces or [] if trace.get("tool_name"))),
        "errors": errors,
        "outcome": delivery.get("outcome"),
    }
    state["progress"] = ([item for item in state.get("progress", []) if isinstance(item, dict)] + [entry])[-PROGRESS_LIMIT:]
    if status == "failed" or errors or delivery.get("status") == "corrected":
        state["last_failure"] = {"request_id": request_id, "status": status, "error_codes": errors,
                                 "delivery": delivery.get("status")}
    return state
