"""商城业务工具：只读查询、草稿前业务预检、确认执行与幂等键、结果未知时的核实、转人工工单草稿。"""
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock

import fakeredis.aioredis
import httpx
import pytest

from agents.actions import ActionDraftStore, ActionError, ActionService
from agents.agent_orchestrator import BillingAgent, EscalationAgent, GeneralAgent, Request, TechnicalAgent
from agents.business import BUSINESS_TOOL_NAMES, MallClient, build_business_tools
from agents.tools import ToolCallError, precheck_action
from core.audit import AuditLog
from core.intent_recognizer import IntentCategory, UrgencyLevel
from mall.app import create_app
from test_chat_reliability import body, services  # noqa: F401

TOKEN = "mall-test-token"


class LoseResponse(httpx.AsyncBaseTransport):
    """写请求送达商城后丢失响应（模拟读超时）。"""

    def __init__(self, inner):
        self.inner = inner

    async def handle_async_request(self, request):
        response = await self.inner.handle_async_request(request)
        if request.method == "POST":
            await response.aread()
            raise httpx.ReadTimeout("response lost", request=request)
        return response


class DropRequest(LoseResponse):
    """写请求还没送达就超时。"""

    async def handle_async_request(self, request):
        if request.method == "POST":
            raise httpx.ReadTimeout("dropped", request=request)
        return await self.inner.handle_async_request(request)


def make_mall(users=("console_user", "demo_user"), wrap=None):
    app = create_app(db_path=":memory:", token=TOKEN, seed_users=list(users))
    transport = httpx.ASGITransport(app=app)
    client = MallClient("http://mall", TOKEN, transport=wrap(transport) if wrap else transport)
    return app.state.store, build_business_tools(client)


def refunds(store, order_id):
    return store.refunds("console_user", order_id)


def req(user="console_user", **kwargs):
    return Request(message=kwargs.pop("message", "查一下"), user_id=user, conv_id="c", language="zh", **kwargs)


def action_service(tools):
    redis = fakeredis.aioredis.FakeRedis(decode_responses=True)
    audit = AuditLog(redis)
    store = ActionDraftStore(redis, audit=audit)
    return store, ActionService(store, lambda agent_type, name: tools.get(name), audit=audit), audit


async def draft(store, spec, args, user="console_user"):
    return await store.create(user_id=user, conv_id="c", request_id="r", agent_type="billing", spec=spec,
                              args=args, lang="zh")


# ── 查询与可见范围 ────────────────────────────────────────────────────────────

@pytest.mark.asyncio
async def test_read_tools_only_see_the_callers_own_orders():
    _, tools = make_mall()
    found = await tools["get_order"].handler(req(), {"order_id": "A12345"})
    assert found["found"] and found["order"]["status_text"] == "已发货"
    assert found["order"]["logistics"]["tracking_no"]
    foreign = await tools["get_order"].handler(req(), {"order_id": "B12345"})
    assert foreign["success"] and foreign["found"] is False and "不属于当前账号" in foreign["message"]
    mine = await tools["list_my_orders"].handler(req(), {})
    assert {order["order_id"] for order in mine["orders"]} == {"A12345", "A12346", "A12347"}
    empty = await tools["get_refund_status"].handler(req(), {"order_id": "A12345"})
    assert empty["refunds"] == [] and empty["message"]


def test_business_tools_are_scoped_by_role_and_actions_need_confirmation():
    _, tools = make_mall()
    assert set(tools) == set(BUSINESS_TOOL_NAMES)
    assert all(tools[name].retry_safe for name in ("get_order", "list_my_orders", "get_refund_status"))
    assert tools["request_refund"].risk_categories == ("money",)
    assert tools["create_ticket"].risk_categories == ("notification",)
    general, billing, technical, escalation = (cls(None, "m") for cls in (GeneralAgent, BillingAgent, TechnicalAgent,
                                                                          EscalationAgent))
    for agent in (general, billing, technical, escalation):
        agent.set_shared_tools(tools)
    assert {"get_order", "request_refund", "cancel_order"} <= set(billing.get_tools())
    assert "create_ticket" not in general.get_tools() and "create_ticket" in escalation.get_tools()
    assert not set(BUSINESS_TOOL_NAMES) & set(technical.get_tools())
    assert "[商城业务系统]" in billing._build_system_prompt(req())
    assert "[商城业务系统]" not in TechnicalAgent(None, "m")._build_system_prompt(req())


# ── 生成草稿前的业务预检 ──────────────────────────────────────────────────────

@pytest.mark.asyncio
@pytest.mark.parametrize("tool,args,reason", [
    ("request_refund", {"order_id": "A12345", "amount": 500}, "最多可退 299"),
    ("request_refund", {"order_id": "B12345", "amount": 10}, "不属于当前账号"),
    ("cancel_order", {"order_id": "A12345"}, "已发货，不能直接取消；可以申请退货退款"),
    ("create_ticket", {"subject": "s", "summary": "x", "order_id": "B12345"}, "不属于当前账号"),
])
async def test_precheck_refuses_what_the_mall_would_reject(tool, args, reason):
    _, tools = make_mall()
    with pytest.raises(ToolCallError) as caught:
        await precheck_action(tools[tool], req(), args, 5)
    assert caught.value.code == "business_rejected" and reason in caught.value.message
    await precheck_action(tools["request_refund"], req(), {"order_id": "A12347", "amount": 100}, 5)


@pytest.mark.asyncio
async def test_agent_loop_drafts_a_valid_refund_but_not_one_over_the_refundable_amount():
    mall_store, tools = make_mall()
    store, _, _ = action_service(tools)
    calls = [
        SimpleNamespace(stop_reason="tool_use", content=[
            SimpleNamespace(type="tool_use", id="a", name="request_refund", input={"order_id": "A12345", "amount": 500}),
            SimpleNamespace(type="tool_use", id="b", name="request_refund", input={"order_id": "A12347", "amount": 159}),
        ]),
        SimpleNamespace(stop_reason="end_turn", content=[SimpleNamespace(type="text", text="请确认退款")]),
    ]
    agent = BillingAgent(SimpleNamespace(messages=SimpleNamespace(create=AsyncMock(side_effect=calls))), "m")
    agent.set_shared_tools(tools)

    async def create(agent_type, spec, args):
        return await store.create(user_id="console_user", conv_id="c", request_id="r", agent_type=agent_type,
                                  spec=spec, args=args, lang="zh")
    request = req(message="帮我退款", create_action_draft=create)
    result = await agent._call_llm(request)
    rejected, drafted = result.tool_traces
    assert rejected["error_code"] == "business_rejected" and rejected["action_draft_id"] is None
    assert drafted["action_draft_id"] and request.action_drafts[0]["summary"] == "为订单 A12347 申请退款 159 元"
    assert refunds(mall_store, "A12347") == []          # 只生成草稿，没有执行


# ── 确认执行与核实 ────────────────────────────────────────────────────────────

@pytest.mark.asyncio
async def test_confirmed_refund_runs_once_with_the_draft_id_as_idempotency_key():
    mall_store, tools = make_mall()
    store, service, _ = action_service(tools)
    pending = await draft(store, tools["request_refund"], {"order_id": "A12347", "amount": 159})
    with pytest.raises(ActionError) as foreign:
        await service.confirm(pending["draft_id"], "demo_user", None)
    assert foreign.value.status_code == 404
    done = await service.confirm(pending["draft_id"], "console_user", None)
    assert done["status"] == "executed" and done["result"]["status"] == "approved"
    with pytest.raises(ActionError) as again:
        await service.confirm(pending["draft_id"], "console_user", None)
    assert again.value.status_code == 409
    assert len(refunds(mall_store, "A12347")) == 1
    assert mall_store.request_result("console_user", pending["draft_id"])["found"]


@pytest.mark.asyncio
async def test_mall_rejection_at_execution_is_a_definite_failure():
    mall_store, tools = make_mall()
    store, service, _ = action_service(tools)
    first = await draft(store, tools["request_refund"], {"order_id": "A12347", "amount": 159})
    second = await draft(store, tools["cancel_order"], {"order_id": "A12347"})
    assert (await service.confirm(first["draft_id"], "console_user", None))["status"] == "executed"
    failed = await service.confirm(second["draft_id"], "console_user", None)
    assert failed["status"] == "failed" and failed["result"]["error_code"] == "business_rejected"


@pytest.mark.asyncio
async def test_lost_response_is_resolved_by_asking_the_mall_with_the_idempotency_key():
    mall_store, tools = make_mall(wrap=LoseResponse)
    store, service, audit = action_service(tools)
    pending = await draft(store, tools["request_refund"], {"order_id": "A12347", "amount": 59})
    done = await service.confirm(pending["draft_id"], "console_user", None)
    assert done["status"] == "executed" and done["verified_at"] and done["error"] is None
    assert done["result"]["amount"] == 59 and len(refunds(mall_store, "A12347")) == 1
    assert [event["event"] for event in await audit.recent(10, "action.")][0] == "action.executed"


@pytest.mark.asyncio
async def test_unsent_request_stays_unknown_and_verify_never_re_executes():
    mall_store, tools = make_mall(wrap=DropRequest)
    store, service, audit = action_service(tools)
    pending = await draft(store, tools["request_refund"], {"order_id": "A12347", "amount": 59})
    unknown = await service.confirm(pending["draft_id"], "console_user", None)
    assert unknown["status"] == "outcome_unknown"
    checked = await service.verify(pending["draft_id"], "console_user", None)
    assert checked["verification"] == "not_found" and checked["status"] == "outcome_unknown"
    assert "尚未生效" in checked["error"] and refunds(mall_store, "A12347") == []
    assert (await audit.recent(1, "action."))[0]["event"] == "action.verified"
    with pytest.raises(ActionError) as foreign:
        await service.verify(pending["draft_id"], "demo_user", None)
    assert foreign.value.status_code == 404


@pytest.mark.asyncio
async def test_verify_is_only_for_unknown_outcomes():
    _, tools = make_mall()
    store, service, _ = action_service(tools)
    pending = await draft(store, tools["request_refund"], {"order_id": "A12347", "amount": 10})
    with pytest.raises(ActionError) as early:
        await service.verify(pending["draft_id"], "console_user", None)
    assert early.value.status_code == 409


# ── 转人工工单 ────────────────────────────────────────────────────────────────

def escalation_request(store, message, **kwargs):
    async def create(agent_type, spec, args):
        return await store.create(user_id="console_user", conv_id="c", request_id="r", agent_type=agent_type,
                                  spec=spec, args=args, lang="zh")
    return req(message=message, intent=IntentCategory.HUMAN_HANDOFF, urgency=UrgencyLevel.MEDIUM,
               create_action_draft=create, **kwargs)


@pytest.mark.asyncio
async def test_handoff_drafts_a_ticket_that_is_submitted_only_after_confirmation():
    mall_store, tools = make_mall()
    store, _, _ = action_service(tools)
    agent = EscalationAgent(None, "m")
    agent.set_shared_tools(tools)
    request = escalation_request(store, "快递三天没动了，帮我转人工", entities={"order_id": ["A12345"]})
    response = await agent.handle(request)
    assert "人工工单" in response.content and "官方客服渠道" not in response.content
    ticket = request.action_drafts[0]
    assert ticket["summary"] == "提交人工工单：快递三天没动了，帮我转人工"
    assert ticket["args"]["order_id"] == "A12345" and "A12345" in ticket["args"]["summary"]
    assert response.tool_traces[0]["action_draft_id"] == ticket["draft_id"]

    service = ActionService(store, lambda agent_type, name: agent.get_tools().get(name))
    done = await service.confirm(ticket["draft_id"], "console_user", None)
    assert done["status"] == "executed" and done["result"]["ticket_id"].startswith("T")
    assert mall_store.one("tickets", "ticket_id", "console_user", done["result"]["ticket_id"])["order_id"] == "A12345"


@pytest.mark.asyncio
async def test_handoff_ticket_drops_an_order_that_is_not_the_users_and_uses_the_goal_as_subject():
    _, tools = make_mall()
    store, _, _ = action_service(tools)
    agent = EscalationAgent(None, "m")
    agent.set_shared_tools(tools)
    request = escalation_request(store, "转人工", entities={"order_id": ["B12345"]},
                                 conversation_state={"goal": {"summary": "退款一直没到账"}})
    await agent.handle(request)
    ticket = request.action_drafts[0]
    assert ticket["summary"] == "提交人工工单：退款一直没到账" and "order_id" not in ticket["args"]


@pytest.mark.asyncio
async def test_handoff_without_the_mall_keeps_the_plain_handoff_text():
    agent = EscalationAgent(None, "m")
    request = escalation_request(None, "转人工")
    response = await agent.handle(request)
    assert "官方客服渠道" in response.content and request.action_drafts == [] and response.tool_traces == []


# ── HTTP 全链路 ───────────────────────────────────────────────────────────────

@pytest.mark.asyncio
async def test_chat_to_confirmation_against_the_mall(services):  # noqa: F811
    memory, orch, model_client, http = services
    mall_store, tools = make_mall(users=("u", "other"))
    orch.set_shared_tools(tools)
    model_client.messages.create.side_effect = [
        SimpleNamespace(stop_reason="tool_use", content=[
            {"type": "tool_use", "id": "q", "name": "get_order", "input": {"order_id": "A12347"}}]),
        SimpleNamespace(stop_reason="tool_use", content=[
            {"type": "tool_use", "id": "r", "name": "request_refund", "input": {"order_id": "A12347", "amount": 159}}]),
        SimpleNamespace(stop_reason="end_turn", content=[{"type": "text", "text": "已为你生成退款申请，确认后提交。"}]),
    ]
    reply = (await http.post("/chat", json=body("A12347 不想要了，帮我退款"))).json()
    assert reply["tools_used"] == ["get_order"]
    pending = reply["pending_actions"][0]
    assert pending["summary"] == "为订单 A12347 申请退款 159 元" and "【待确认】" in reply["response"]
    assert mall_store.refunds("u", "A12347") == []

    confirmed = (await http.post(f"/actions/{pending['draft_id']}/confirm", json={"user_id": "u"})).json()
    assert confirmed["status"] == "executed" and confirmed["result"]["status"] == "approved"
    assert len(mall_store.refunds("u", "A12347")) == 1
    verify = await http.post(f"/actions/{pending['draft_id']}/verify", json={"user_id": "u"})
    assert verify.status_code == 409
    events = [event["event"] for event in (await http.get("/admin/audit", params={"event": "action."})).json()["items"]]
    assert events[:3] == ["action.denied", "action.executed", "action.confirm_requested"]
    assert json.loads(await memory._redis.get(f"action_draft:{pending['draft_id']}"))["status"] == "executed"
