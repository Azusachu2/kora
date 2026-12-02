"""Agent 边界：工具契约与错误码、执行边界、状态（目标/缺口/进展）、审计记录、交付检查。"""
import asyncio
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

import api.main as api
from agents import tools
from agents.agent_orchestrator import GeneralAgent, Request
from agents.delivery import check_delivery
from agents.tools import AgentToolSpec, tool_definition
from core.audit import AuditLog, AuditUnavailable
from core.conversation_state import merge_state, record_turn
from core.intent_recognizer import IntentCategory, UrgencyLevel
from test_chat_reliability import body, refund_tool, services, text_response, tool_use  # noqa: F401
from tooling.tool_manager import MCPToolManager, Tool

OPEN = {"type": "object"}


def call(tool_id, name, args=None):
    return SimpleNamespace(type="tool_use", id=tool_id, name=name, input=args or {})


def model(*responses):
    return SimpleNamespace(messages=SimpleNamespace(create=AsyncMock(side_effect=list(responses))))


def reply(*blocks):
    return SimpleNamespace(stop_reason="tool_use", content=list(blocks))


def text(value):
    return SimpleNamespace(stop_reason="end_turn", content=[SimpleNamespace(type="text", text=value)])


def run_agent(llm, specs, **request):
    agent = GeneralAgent(llm, "test-model")
    agent.set_shared_tools(specs)
    return asyncio.run(agent._call_llm(Request(message=request.pop("message", "帮我看看"), user_id="u", conv_id="c",
                                               **request)))


# ── 工具边界：返回值说明与错误码 ─────────────────────────────────────────────────

def test_every_local_tool_declares_its_return_fields_for_the_model():
    specs = {**tools.general_tools(), **tools.technical_tools(), **tools.billing_tools(),
             **tools.escalation_tools(), **tools.build_shared_rag_tools(None)}
    assert all(spec.returns for spec in specs.values())
    assert "返回字段：meaning（错误码含义）" in tool_definition(specs["lookup_error_code"])["description"]


def test_tool_manager_classifies_failures_with_error_codes():
    async def scenario():
        manager = MCPToolManager(api_key="test")

        async def slow(params, context):
            await asyncio.sleep(1)

        async def broken(params, context):
            raise RuntimeError("down")

        manager.register(Tool("slow", "d", slow, {"type": "object"}, timeout_s=0.01))
        manager.register(Tool("broken", "d", broken, {"type": "object", "properties": {"q": {"type": "string"}}}))
        codes = [(await manager.call("missing", {})).error_code,
                 (await manager.call("broken", {"q": 1})).error_code,
                 (await manager.call("slow", {})).error_code,
                 (await manager.call("broken", {})).error_code]
        manager._tools["broken"].breaker.state = manager._tools["broken"].breaker.state.__class__.OPEN
        manager._tools["broken"].breaker.opened_at = __import__("time").monotonic()
        codes.append((await manager.call("broken", {})).error_code)
        await manager._client.close()
        return codes

    assert asyncio.run(scenario()) == ["not_found", "invalid_args", "timeout", "upstream_error", "circuit_open"]


def test_executor_reports_error_codes_and_failed_results_get_tool_error():
    failing = AsyncMock(return_value={"success": False, "error": "外部系统拒绝"})
    llm = model(reply(call("a", "nope"), call("b", "strict", {"x": 1}), call("c", "fails")), text("好的"))
    result = run_agent(llm, {
        "strict": AgentToolSpec("strict", "d", {"type": "object", "additionalProperties": False}, failing, retry_safe=True),
        "fails": AgentToolSpec("fails", "d", OPEN, failing, retry_safe=True),
    })
    assert [t["error_code"] for t in result.tool_traces] == ["not_allowed", "invalid_args", "tool_error"]
    sent = llm.messages.create.await_args_list[1].kwargs["messages"][-1]["content"]
    assert [json.loads(item["content"])["error_code"] for item in sent] == ["not_allowed", "invalid_args", "tool_error"]


# ── 执行边界：调用上限、连续失败停止、超时、重试次数 ─────────────────────────────

def test_tool_calls_beyond_the_per_response_limit_are_not_executed(monkeypatch):
    monkeypatch.setenv("KORA_MAX_TOOL_CALLS_PER_RESPONSE", "4")
    probe = AsyncMock(return_value={"success": True})
    result = run_agent(model(reply(*(call(f"t{i}", "probe", {"i": i}) for i in range(6))), text("好的")),
                       {"probe": AgentToolSpec("probe", "d", OPEN, probe, retry_safe=True)})
    assert probe.await_count == 4
    assert [t["error_code"] for t in result.tool_traces][-2:] == ["limit_exceeded", "limit_exceeded"]


def test_a_tool_that_fails_twice_is_not_called_again(monkeypatch):
    monkeypatch.setenv("KORA_AGENT_MAX_ROUNDS", "4")
    flaky = AsyncMock(return_value={"success": False, "error_code": "upstream_error", "error": "超时"})
    result = run_agent(model(*(reply(call(f"t{i}", "flaky")) for i in range(3)), text("暂时查不到")),
                       {"flaky": AgentToolSpec("flaky", "d", OPEN, flaky, retry_safe=True)})
    assert flaky.await_count == 2 and result.content == "暂时查不到"
    assert [t["error_code"] for t in result.tool_traces] == ["upstream_error", "upstream_error", "repeated_failure"]


def test_async_local_tools_time_out(monkeypatch):
    monkeypatch.setenv("KORA_TOOL_TIMEOUT_S", "0.05")

    async def hang(req, args):
        await asyncio.sleep(1)

    result = run_agent(model(reply(call("t", "hang")), text("稍后再试")),
                       {"hang": AgentToolSpec("hang", "d", OPEN, hang, retry_safe=True)})
    assert result.tool_traces[0]["error_code"] == "timeout" and result.tool_traces[0]["latency_ms"] < 900


def test_model_retry_count_is_explicit_and_configurable(monkeypatch):
    async def clients():
        default = MCPToolManager(api_key="test")
        monkeypatch.setenv("KORA_LLM_MAX_RETRIES", "0")
        none = MCPToolManager(api_key="test")
        values = (default._client.max_retries, none._client.max_retries)
        await default._client.close()
        await none._client.close()
        return values

    monkeypatch.delenv("KORA_LLM_MAX_RETRIES", raising=False)
    assert asyncio.run(clients()) == (2, 0)


# ── 状态：目标、缺口、进展、失败 ────────────────────────────────────────────────

def test_state_tracks_goal_missing_fields_and_progress():
    state = merge_state({}, {}, "billing", "帮我退款", "r1", intent="refund")
    assert state["goal"]["intent"] == "refund" and state["goal"]["since"] == "r1" and state["missing"] == ["order_id"]
    thanks = merge_state(state, {}, "feedback", "谢谢", "r2", intent="feedback")
    assert thanks["goal"] == state["goal"] and thanks["missing"] == ["order_id"]
    with_order = merge_state(thanks, {"order_id": ["A12345"]}, "billing", "订单 A12345", "r3", intent="refund")
    assert with_order["missing"] == [] and with_order["goal"]["since"] == "r1"
    for index in range(7):
        record_turn(with_order, f"t{index}", intent="refund", status="success",
                    tool_traces=[{"tool_name": "search_knowledge_base"}], delivery={"outcome": "answered"})
    assert len(with_order["progress"]) == 5 and with_order["progress"][-1]["request_id"] == "t6"
    record_turn(with_order, "bad", intent="refund", status="success",
                tool_traces=[{"tool_name": "x", "error_code": "timeout"}], delivery={"status": "ok"})
    assert with_order["last_failure"] == {"request_id": "bad", "status": "success", "error_codes": ["timeout"], "delivery": "ok"}
    new_task = merge_state(with_order, {}, "technical", "换个问题，登录失败", "r9", intent="technical_login")
    assert new_task["goal"]["since"] == "r9" and new_task["progress"] == [] and "last_failure" not in new_task


def test_role_packet_tells_the_agent_which_fields_are_still_missing():
    req = Request(message="帮我退款", user_id="u", conv_id="c", intent=IntentCategory.REFUND, intent_group="billing",
                  urgency=UrgencyLevel.LOW, conversation_state=merge_state({}, {}, "billing", "帮我退款", "r1", intent="refund"))
    packet = json.loads(GeneralAgent(model(), "m")._build_role_packet(req))
    assert packet["missing_fields"] == ["order_id"] and packet["goal"]["intent"] == "refund"


# ── 交付检查 ───────────────────────────────────────────────────────────────────

def check(content, traces=(), knowledge=None, drafts=(), status="success", lang="zh"):
    return check_delivery(content, tool_traces=list(traces), knowledge=knowledge, drafts=list(drafts), status=status, lang=lang)


def test_unbacked_completion_claims_are_corrected():
    content, report = check("好的，我已为您办理退款，3-5 个工作日到账。")
    assert report["status"] == "corrected" and report["unbacked_claims"] == ["我已为您办理"]
    assert content.endswith("【更正】上面提到的“我已为您办理”本轮并没有实际执行，请以实际处理结果为准。")
    assert report["unverified_facts"] == ["3-5 个工作日"]
    en, en_report = check("Done — I've refunded your order.", lang="en")
    assert en_report["unbacked_claims"] == ["I've refunded"] and "[Correction]" in en
    # 用户自己的动作、进行中的处理、还没完成的说明都不算完成声明。
    for safe in ("您已提交的申请会在 1-3 个工作日审核。", "我们正在处理，请稍候。", "我已了解您的情况。"):
        assert check(safe)[1]["unbacked_claims"] == []


def test_lookup_claims_need_evidence_from_this_turn():
    assert check("已为您查到相关政策。", knowledge=[{"title": "退款政策"}])[1]["status"] == "ok"
    assert check("已为您查到相关政策。")[1]["status"] == "corrected"
    traced = [{"tool_name": "lookup_error_code", "success": True, "result_success": None}]
    assert check("我已经查到 401 的含义。", traces=traced)[1]["status"] == "ok"
    assert check("退款 5-7 个工作日到账。", knowledge=[{"title": "退款政策"}])[1]["unverified_facts"] == []


def test_claim_rules_on_the_labeled_phrasing_set():
    from pathlib import Path
    from agents.delivery import _LOOKUP_VERBS, _claims
    rows = [json.loads(line) for line in
            (Path(__file__).parent.parent / "evaluation/datasets/delivery_claims.jsonl").read_text(encoding="utf-8").splitlines()]
    wrong = []
    for row in rows:
        found = _claims(row["text"])
        kind = (("lookup" if found[0][1] in _LOOKUP_VERBS else "action") if found else None)
        if kind != row["claim"]:
            wrong.append((row["id"], row["text"], found))
    assert not wrong, wrong
    assert sum(1 for row in rows if row["claim"]) >= 20 and sum(1 for row in rows if not row["claim"]) >= 20


def test_delivery_outcome_reflects_what_happens_next():
    assert check("方便发一下订单号吗？")[1]["outcome"] == "awaiting_user"
    # 问句后面跟一句说明，仍然是在等用户回复。
    assert check("我没法直接查到你的订单，方便发一下订单号吗？我帮你判断要不要转专人。")[1]["outcome"] == "awaiting_user"
    assert check("先试试清除缓存。\n\n如果还不行再联系我们。")[1]["outcome"] == "answered"
    assert check("请确认。", drafts=[{"draft_id": "act_x"}])[1]["outcome"] == "pending_confirmation"
    assert check("抱歉。", status="failed")[1]["outcome"] == "failed"


@pytest.mark.asyncio
async def test_chat_reply_claiming_an_unexecuted_refund_is_corrected_and_traced(services):  # noqa: F811
    memory, orch, model_client, http = services
    model_client.messages.create.side_effect = [text_response("我已为您办理退款，请留意到账。")]
    reply_json = (await http.post("/chat", json=body())).json()
    assert "【更正】" in reply_json["response"] and "已为您办理" in reply_json["response"]
    trace = await memory.get_trace(reply_json["request_id"])
    assert trace["delivery"]["status"] == "corrected"
    session = json.loads(await memory._redis.get(memory._state_key("u", "c")))
    assert session["last_failure"]["delivery"] == "corrected" and session["progress"][-1]["outcome"] == "answered"


# ── 审计记录 ───────────────────────────────────────────────────────────────────

@pytest.mark.asyncio
async def test_drafts_confirmations_rejections_and_denials_are_audited(services):  # noqa: F811
    memory, orch, model_client, http = services
    refund = AsyncMock(return_value={"success": True, "password": "should-not-leak"})
    orch.set_shared_tools({"refund": refund_tool(refund)})
    model_client.messages.create.side_effect = [tool_use(30), text_response("请确认"), tool_use(40), text_response("请确认")]
    first = (await http.post("/chat", json=body(request_id="r1"))).json()["pending_actions"][0]["draft_id"]
    second = (await http.post("/chat", json=body(request_id="r2"))).json()["pending_actions"][0]["draft_id"]
    assert (await http.post(f"/actions/{first}/confirm", json={"user_id": "intruder"})).status_code == 404
    assert (await http.post(f"/actions/{first}/confirm", json={"user_id": "u"})).json()["status"] == "executed"
    assert (await http.post(f"/actions/{second}/reject", json={"user_id": "u"})).json()["status"] == "rejected"

    events = (await http.get("/admin/audit", params={"event": "action."})).json()["items"]
    names = [event["event"] for event in reversed(events)]
    assert names == ["action.draft_created", "action.draft_created", "action.denied", "action.confirm_requested",
                     "action.executed", "action.rejected"]
    executed = next(event for event in events if event["event"] == "action.executed")
    assert executed["draft_id"] == first and executed["user_id"] == "u" and executed["result"]["password"] == "[REDACTED]"


@pytest.mark.asyncio
async def test_no_execution_without_an_audit_record(services, monkeypatch):  # noqa: F811
    memory, orch, model_client, http = services
    refund = AsyncMock(return_value={"success": True})
    orch.set_shared_tools({"refund": refund_tool(refund)})
    model_client.messages.create.side_effect = [tool_use(), text_response("请确认")]
    draft_id = (await http.post("/chat", json=body())).json()["pending_actions"][0]["draft_id"]
    original = AuditLog.record

    async def failing(self, event, *, strict=False, **fields):
        if strict:
            raise AuditUnavailable(event)
        return await original(self, event, strict=strict, **fields)

    monkeypatch.setattr(AuditLog, "record", failing)
    response = await http.post(f"/actions/{draft_id}/confirm", json={"user_id": "u"})
    assert response.status_code == 503 and refund.await_count == 0
    assert (await http.get(f"/actions/{draft_id}", params={"user_id": "u"})).json()["status"] == "pending"


@pytest.mark.asyncio
async def test_admin_write_requests_are_audited_but_reads_are_not(services, monkeypatch):  # noqa: F811
    memory, orch, model_client, http = services
    monkeypatch.setattr(api, "_skill_manager", None)
    assert (await http.post("/skills/reload")).status_code == 503
    await http.get("/admin/audit")
    events = (await http.get("/admin/audit", params={"event": "admin."})).json()["items"]
    assert [(e["method"], e["path"], e["status"], e["auth"]) for e in events] == [("POST", "/skills/reload", 503, "disabled")]
