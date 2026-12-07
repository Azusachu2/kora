"""用户在对话里改主意时撤回之前轮次的待确认草稿；同一请求内相同的只读工具调用只执行一次。"""
import asyncio
import json
from collections import deque
from types import SimpleNamespace
from unittest.mock import AsyncMock

import fakeredis.aioredis
import httpx
import pytest

from agents.actions import ActionDraftStore, ActionError, ActionService, withdrawn_notice
from agents.agent_orchestrator import (AgentOrchestrator, AgentType, BillingAgent, GeneralAgent, Request,
                                       ResponseComposer, RoutingDecision, _run_tool)
from agents.business import MallClient, build_business_tools
from agents.delivery import check_delivery
from agents.tools import make_tool
from core.audit import AuditLog
from core.intent_recognizer import IntentCategory
from evaluation import benchmark as bench
from mall.app import create_app
from test_chat_reliability import body, services  # noqa: F401

TOKEN = "mall-test-token"


class CountingTransport(httpx.AsyncBaseTransport):
    """记下发到商城的每个请求，用来确认相同的查询只访问了一次。"""

    def __init__(self, inner):
        self.inner, self.paths = inner, []

    async def handle_async_request(self, request):
        self.paths.append((request.method, request.url.path))
        return await self.inner.handle_async_request(request)


def make_mall(users=("u",)):
    app = create_app(db_path=":memory:", token=TOKEN, seed_users=list(users))
    transport = CountingTransport(httpx.ASGITransport(app=app))
    return app.state.store, build_business_tools(MallClient("http://mall", TOKEN, transport=transport)), transport


def action_store():
    redis = fakeredis.aioredis.FakeRedis(decode_responses=True)
    audit = AuditLog(redis)
    store = ActionDraftStore(redis, audit=audit)
    return store, ActionService(store, lambda agent_type, name: None, audit=audit), audit


async def draft(store, spec, args, *, conv="c", request="earlier", user="u"):
    return await store.create(user_id=user, conv_id=conv, request_id=request, agent_type="billing", spec=spec,
                              args=args, lang="zh")


def text(content):
    return SimpleNamespace(stop_reason="end_turn", content=[{"type": "text", "text": content}])


def tool_use(call_id, name, args):
    return SimpleNamespace(stop_reason="tool_use", content=[{"type": "tool_use", "id": call_id, "name": name, "input": args}])


def model(*replies):
    return SimpleNamespace(messages=SimpleNamespace(create=AsyncMock(side_effect=list(replies))))


# ── 撤回 ──────────────────────────────────────────────────────────────────────

@pytest.mark.asyncio
async def test_withdraw_only_touches_earlier_pending_drafts_of_the_same_conversation():
    _, tools, _ = make_mall()
    store, service, audit = action_store()
    refund = await draft(store, tools["request_refund"], {"order_id": "A12346", "amount": 89})
    cancel = await draft(store, tools["cancel_order"], {"order_id": "A12347"})
    current = await draft(store, tools["request_refund"], {"order_id": "A12346", "amount": 44.5}, request="now")
    elsewhere = [await draft(store, tools["cancel_order"], {"order_id": "A12347"}, conv="other"),
                 await draft(store, tools["cancel_order"], {"order_id": "A12347"}, user="intruder")]
    pending = await store.pending_in_conversation("u", "c")
    assert {d["draft_id"] for d in pending} == {refund["draft_id"], cancel["draft_id"], current["draft_id"]}

    withdrawn = await service.withdraw_pending("u", "c", tool_name="request_refund", exclude_request="now",
                                               request_id="now")
    assert [d["draft_id"] for d in withdrawn] == [refund["draft_id"]]
    assert withdrawn[0]["status"] == "rejected" and withdrawn[0]["withdrawn"] is True
    assert (await store.get(current["draft_id"]))["status"] == "pending"      # 本轮刚生成的不撤回
    assert (await store.get(cancel["draft_id"]))["status"] == "pending"       # 工具不符

    by_order = await service.withdraw_pending("u", "c", order_id="a12347", exclude_request="now")
    assert [d["tool_name"] for d in by_order] == ["cancel_order"]            # 订单号不区分大小写
    assert await service.withdraw_pending("u", "c", exclude_request="now") == []     # 撤回过的不会再撤一次
    for other in elsewhere:
        assert (await store.get(other["draft_id"]))["status"] == "pending"   # 别的会话、别的用户不受影响
    assert [d["draft_id"] for d in await store.pending_in_conversation("u", "c")] == [current["draft_id"]]

    with pytest.raises(ActionError) as denied:
        await service.confirm(refund["draft_id"], "u", None)                 # 撤回后不能再确认执行
    assert denied.value.status_code == 409
    events = await audit.recent(event="action.withdrawn")
    assert {e["draft_id"] for e in events} == {refund["draft_id"], cancel["draft_id"]}
    assert all(e.get("by_request") for e in events if e["draft_id"] == refund["draft_id"])


def test_withdrawn_notice_is_fixed_text_in_the_users_language():
    drafts = [{"summary": "为订单 A12346 申请退款 89 元"}, {"summary": "取消订单 A12347"}]
    assert withdrawn_notice([], "zh") == ""
    zh = withdrawn_notice(drafts, "zh")
    assert zh.startswith("\n\n【已撤回】") and "为订单 A12346 申请退款 89 元；取消订单 A12347" in zh
    assert withdrawn_notice(drafts[:1], "en").startswith("\n\n[Withdrawn]")
    # 括注写的是执行后的效果，撤回后不会发生，不出现在撤回提示里。
    cancel = [{"summary": "取消订单 A12347（已付款项原路退回）"}]
    assert withdrawn_notice(cancel, "zh").endswith("不会执行：取消订单 A12347。")
    english = [{"summary": "Cancel order A12347 (any payment is refunded to the original method)"}]
    assert withdrawn_notice(english, "en").endswith("carried out: Cancel order A12347.")


def test_withdraw_tool_and_pending_list_appear_only_when_earlier_drafts_exist():
    agent = BillingAgent(model(), "m")
    pending = [{"draft_id": "act_x", "tool_name": "request_refund", "summary": "为订单 A12346 申请退款 89 元"}]

    def request(**kwargs):
        return Request(message="算了不退了", user_id="u", conv_id="c", language="zh", intent=IntentCategory.REFUND, **kwargs)
    plain = request()
    assert "withdraw_pending_actions" not in agent._tools_for(plain)
    assert "pending_actions" not in json.loads(agent._build_role_packet(plain))
    assert "withdraw_pending_actions" not in agent._tools_for(request(earlier_pending=pending))    # 入口没给撤回函数
    ready = request(earlier_pending=pending, withdraw_action_drafts=AsyncMock(return_value=[]))
    assert "withdraw_pending_actions" in agent._tools_for(ready)
    assert json.loads(agent._build_role_packet(ready))["pending_actions"] == [
        {"tool_name": "request_refund", "summary": "为订单 A12346 申请退款 89 元"}]
    assert "[待确认操作]" in agent._build_system_prompt(ready)
    thanks = Request(message="谢谢", user_id="u", conv_id="c", language="zh", intent=IntentCategory.FEEDBACK,
                     earlier_pending=pending, withdraw_action_drafts=AsyncMock())
    assert agent._tools_for(thanks) == {}


@pytest.mark.parametrize("reply, withdrawn, ok", [
    ("好的，已为您撤回这笔退款申请。", [{"tool_name": "request_refund"}], True),
    ("好的，已为您撤回这笔退款申请。", None, False),                       # 没有撤回却说撤回了
    ("好的，已为您取消这笔退款申请。", [{"tool_name": "request_refund"}], True),
    ("好的，已为您取消订单。", [{"tool_name": "cancel_order"}], False),    # 撤回的是取消草稿，订单并没有取消
    ("已为您退款。", [{"tool_name": "request_refund"}], False),           # 撤回不能证明退了款
    ("I've withdrawn the refund request.", [{"tool_name": "request_refund"}], True),
    ("I've withdrawn the refund request.", [], False),
])
def test_withdrawal_backs_only_withdraw_claims(reply, withdrawn, ok):
    content, report = check_delivery(reply, tool_traces=[], knowledge=None, drafts=[], status="success",
                                     lang="zh", withdrawn=withdrawn)
    assert (report["status"] != "corrected") is ok, report
    assert report["evidence"]["withdrawn"] == len(withdrawn or [])
    assert (content == reply) is ok


@pytest.mark.asyncio
async def test_chat_turn_withdraws_the_draft_from_an_earlier_turn(services):  # noqa: F811
    memory, orch, model_client, http = services
    mall_store, tools, _ = make_mall(users=("u", "other"))
    orch.set_shared_tools(tools)
    model_client.messages.create.side_effect = [
        tool_use("q", "get_order", {"order_id": "A12347"}),
        tool_use("r", "request_refund", {"order_id": "A12347", "amount": 159}),
        text("已生成退款申请，确认后提交。"),
        tool_use("w", "withdraw_pending_actions", {"tool_name": "request_refund"}),
        text("好的，已为您撤回这笔退款申请。"),
    ]
    first = (await http.post("/chat", json=body("A12347 不想要了，帮我退款", request_id="one"))).json()
    pending = first["pending_actions"][0]
    assert first["withdrawn_actions"] == []

    second = (await http.post("/chat", json=body("算了，还是不退了", request_id="two"))).json()
    assert [d["draft_id"] for d in second["withdrawn_actions"]] == [pending["draft_id"]]
    assert second["pending_actions"] == [] and "【已撤回】" in second["response"]
    assert "【待确认】" not in second["response"] and "不会执行" in second["response"]
    call = model_client.messages.create.call_args_list[3].kwargs
    assert "withdraw_pending_actions" in [tool["name"] for tool in call["tools"]]
    assert any("pending_actions" in str(message["content"]) for message in call["messages"])

    stored = json.loads(await memory._redis.get(f"action_draft:{pending['draft_id']}"))
    assert stored["status"] == "rejected" and stored["withdrawn"] is True
    confirm = await http.post(f"/actions/{pending['draft_id']}/confirm", json={"user_id": "u"})
    assert confirm.status_code == 409 and mall_store.refunds("u", "A12347") == []
    events = [e["event"] for e in (await http.get("/admin/audit", params={"event": "action."})).json()["items"]]
    assert "action.withdrawn" in events


# ── 相同查询只执行一次 ────────────────────────────────────────────────────────

@pytest.mark.asyncio
async def test_parallel_agents_share_one_lookup_of_the_same_order():
    _, tools, transport = make_mall()
    lookup = tool_use("g", "get_order", {"order_id": "A12345"})
    orch = AgentOrchestrator.__new__(AgentOrchestrator)
    orch._pool = {AgentType.GENERAL: [GeneralAgent(model(lookup, text("A12345 运输中。")), "m")],
                  AgentType.BILLING: [BillingAgent(model(lookup, text("签收后可以申请退款。")), "m")]}
    orch._composer = ResponseComposer(model(text("A12345 运输中，签收后可以申请退款。")), "m")
    orch._recent_tool_traces = deque(maxlen=10)
    orch.set_shared_tools(tools)
    req = Request(message="A12345 到哪了，能退款吗", user_id="u", conv_id="c", language="zh",
                  intent=IntentCategory.REFUND, conversation_state={})
    result = await orch.run_parallel(req, RoutingDecision(AgentType.GENERAL, [AgentType.BILLING]))

    lookups = [t for t in result.tool_traces if t.get("tool_name") == "get_order"]
    assert {t["agent_type"] for t in lookups} == {"general", "billing"}
    assert sorted(t["shared"] for t in lookups) == [False, True] and all(t["result_success"] for t in lookups)
    assert transport.paths.count(("GET", "/orders/A12345")) == 1
    fields = bench.tool_call_fields(result.tool_traces)
    assert (fields["duplicate_calls"], fields["duplicate_executions"]) == (1, 0)     # 模型仍算重复调用，后端只查一次
    summary = bench.tool_call_summary([{"id": "x", **fields}])
    assert summary["duplicate_call_rate"]["rate"] == 0.5 and summary["duplicate_execution_rate"]["rate"] == 0.0
    # 轨迹按 Agent 排列：后执行、复用结果的一方可能排在前面，不能因此把先执行的那次算成重复执行。
    reordered = sorted(result.tool_traces, key=lambda t: not t.get("shared"))
    assert bench.tool_call_fields(reordered)["duplicate_executions"] == 0


def test_duplicate_executions_count_real_backend_calls_only():
    def call(shared=False, kind="ok", order="A1"):
        return {"tool": "get_order", "args": {"order_id": order}, "kind": kind, "shared": shared}
    assert bench.duplicate_executions([call(), call(shared=True)]) == 0
    assert bench.duplicate_executions([call(shared=True), call()]) == 0
    assert bench.duplicate_executions([call(), call()]) == 1                   # 两次都访问了后端
    assert bench.duplicate_executions([call(), call(kind="invalid")]) == 0     # 被拦下的没有执行
    assert bench.duplicate_executions([call(), call(order="A2")]) == 0         # 参数不同不算重复


@pytest.mark.asyncio
async def test_failed_results_are_not_reused_and_side_effect_tools_are_never_shared():
    calls = []

    async def flaky(req, args):
        calls.append(args)
        return {"success": len(calls) > 1, "error_code": None if len(calls) > 1 else "upstream_error"}
    probe = make_tool("probe", "probe", {"q": {"type": "string"}}, flaky, retry_safe=True)
    req = Request(message="x", user_id="u", conv_id="c", language="zh")
    outcomes = [await _run_tool(probe, req, {"q": "a"}, 1) for _ in range(3)]
    assert [(result["success"], shared) for result, shared in outcomes] == [(False, False), (True, False), (True, True)]
    assert len(calls) == 2                         # 失败后重新查询；成功后复用

    writes = []

    async def write(req, args):
        writes.append(args)
        return {"success": True}
    side_effect = make_tool("write", "write", {}, write, retry_safe=False)
    for _ in range(2):
        assert (await _run_tool(side_effect, req, {}, 1))[1] is False
    assert len(writes) == 2


@pytest.mark.asyncio
async def test_a_timeout_cancels_only_the_callers_own_lookup():
    started = asyncio.Event()

    async def slow(req, args):
        started.set()
        await asyncio.sleep(10)
    spec = make_tool("slow", "slow", {}, slow, retry_safe=True)
    req = Request(message="x", user_id="u", conv_id="c", language="zh")
    owner = asyncio.create_task(_run_tool(spec, req, {}, 0.2))
    await started.wait()
    with pytest.raises(asyncio.TimeoutError):
        await _run_tool(spec, req, {}, 0.01)        # 等同一结果的一方超时，不取消别人的调用
    task, = req.shared_tool_results.values()
    assert not task.done()
    with pytest.raises(asyncio.TimeoutError):
        await owner                                 # 发起方超时才取消
    await asyncio.sleep(0)
    assert task.cancelled()
