"""查询工具与动作工具的区分：本地工具显式声明、MCP 描述如实标注、调试接口拒绝动作工具。"""
import asyncio
import pathlib
import sys
import types
from types import SimpleNamespace
from unittest.mock import AsyncMock

import httpx
import pytest

try:
    import chromadb  # noqa: F401
except ModuleNotFoundError:
    sys.modules["chromadb"] = types.ModuleType("chromadb")

import api.main as api
from agents import tools
from agents.agent_orchestrator import GeneralAgent, Request
from agents.tools import AgentToolSpec
from tooling.mcp_client import MCPServerConfig, StandardMCPClient
from tooling.tool_manager import MCPToolManager


def test_draft_summary_is_readable_and_notice_hides_internal_details():
    from agents import actions
    noop = lambda req, args: None
    plain = AgentToolSpec("refund", "退款", {"type": "object"}, noop, retry_safe=False, risk_categories=("money",))
    worded = AgentToolSpec("refund", "退款", {"type": "object"}, noop, retry_safe=False, risk_categories=("money",),
                           confirm_text={"zh": "退款 {amount:g} 元（订单 {order_id}）", "en": "Refund {amount:g} for order {order_id}"})
    args = {"amount": 30.0, "order_id": "A1"}
    assert actions.summarize(worded, args, "zh") == "退款 30 元（订单 A1）"
    assert actions.summarize(worded, args, "en") == "Refund 30 for order A1"
    # 没有模板，或模板缺参数时，退回“工具名（参数）”，不出现 JSON 大括号。
    assert actions.summarize(plain, args, "zh") == "refund（amount：30.0，order_id：A1）"
    assert actions.summarize(plain, args, "en") == "refund (amount: 30.0, order_id: A1)"
    assert actions.summarize(worded, {"amount": 5}, "zh") == "refund（amount：5）"
    assert actions.summarize(plain, {}, "zh") == "refund（无参数）"

    drafts = [{"summary": "退款 30 元（订单 A1）", "draft_id": "act_secret"}, {"summary": "删除收货地址", "draft_id": "act_other"}]
    zh = actions.pending_notice(drafts, "zh")
    assert "还没有执行" in zh and "退款 30 元（订单 A1）；删除收货地址" in zh and "act_" not in zh
    en = actions.pending_notice(drafts[:1], "en")
    assert "Not done yet" in en and "act_" not in en
    assert actions.pending_notice([], "en") == ""
    with pytest.raises(ValueError):
        AgentToolSpec("w", "d", {"type": "object"}, noop, retry_safe=False, confirm_text={"zh": ""})


def test_action_spec_must_carry_a_risk_category_and_cannot_be_retry_safe():
    noop = lambda req, args: None
    assert AgentToolSpec("w", "d", {"type": "object"}, noop, retry_safe=False).risk_categories == ("modify",)
    with pytest.raises(ValueError):
        AgentToolSpec("w", "d", {"type": "object"}, noop, retry_safe=True, risk_categories=("money",))
    with pytest.raises(ValueError):
        AgentToolSpec("w", "d", {"type": "object"}, noop, retry_safe=False, risk_categories=("unknown",))
    with pytest.raises(ValueError):
        MCPServerConfig(name="x", transport="streamable_http", url="https://example.com/mcp",
                        allowed_tools=["a"], agents=["general"], risk_categories=["money"])


def test_high_risk_tool_is_refused_when_entry_has_no_confirmation_channel():
    async def run():
        handler = AsyncMock()
        llm = SimpleNamespace(messages=SimpleNamespace(create=AsyncMock(side_effect=[
            SimpleNamespace(stop_reason="tool_use", content=[SimpleNamespace(type="tool_use", id="t", name="wipe", input={})]),
            SimpleNamespace(stop_reason="end_turn", content=[SimpleNamespace(type="text", text="未执行")]),
        ])))
        agent = GeneralAgent(llm, "test-model")
        agent.set_shared_tools({"wipe": AgentToolSpec("wipe", "删除", {"type": "object"}, handler,
                                                      retry_safe=False, risk_categories=("delete",))})
        result = await agent._call_llm(Request(message="删掉", user_id="u", conv_id="c"))
        assert handler.await_count == 0
        assert result.tool_traces[0]["success"] is False and "二次确认" in result.tool_traces[0]["error"]
    asyncio.run(run())


def test_make_tool_requires_explicit_retry_safe():
    with pytest.raises(TypeError):
        tools.make_tool("refund", "退款", {}, lambda req, args: None)
    action = tools.make_tool("refund", "退款", {}, lambda req, args: None,
                             retry_safe=False, allowed_agents=("billing",))
    assert action.retry_safe is False and action.allowed_agents == ("billing",)


def test_builtin_local_tools_are_all_read_only():
    specs = {}
    for factory in (tools.general_tools, tools.technical_tools, tools.billing_tools, tools.escalation_tools):
        specs.update(factory())
    specs.update(tools.build_shared_rag_tools(None))
    assert len(specs) == 8
    assert all(spec.retry_safe for spec in specs.values())


def test_non_read_only_mcp_server_labels_action_tools():
    async def run():
        manager = MCPToolManager(api_key="test")
        config = MCPServerConfig(name="fixture", transport="stdio", read_only=False,
            allowed_tools=["read_document", "dangerous_write"], agents=["general"],
            command=sys.executable, args=[str(pathlib.Path(__file__).with_name("mcp_fixture_server.py"))])
        client = StandardMCPClient(manager, [config])
        try:
            await client.start()
            specs = client.agent_tools()
            read, write = specs["mcp_fixture_read_document"], specs["mcp_fixture_dangerous_write"]
            assert read.retry_safe and read.description.startswith("外部 MCP 资料工具（只读）")
            assert not write.retry_safe and write.description.startswith("外部 MCP 动作工具")
            assert write.risk_categories == ("delete",) and read.risk_categories == ()
            assert client.is_read_only_tool("mcp_fixture_read_document")
            assert not client.is_read_only_tool("mcp_fixture_dangerous_write")
            assert not client.is_read_only_tool("missing")
            assert manager._tools["mcp_fixture_dangerous_write"].cache_ttl == 0
        finally:
            await client.close()
            await manager._client.close()
    asyncio.run(run())


@pytest.mark.asyncio
@pytest.mark.parametrize("read_only, status", [(True, 200), (False, 403)])
async def test_mcp_debug_endpoint_only_calls_read_only_tools(monkeypatch, read_only, status):
    monkeypatch.setenv("KORA_ENV", "development")
    monkeypatch.delenv("KORA_API_TOKENS", raising=False)
    bridge = SimpleNamespace(owns_tool=lambda name: True, is_read_only_tool=lambda name: read_only)
    manager = SimpleNamespace(call=AsyncMock(return_value=SimpleNamespace(
        success=True, data={"ok": True}, error=None, cached=False, latency_ms=1.0)))
    monkeypatch.setattr(api, "_mcp_client", bridge)
    monkeypatch.setattr(api, "_tool_manager", manager)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=api.app), base_url="http://test") as http:
        response = await http.post("/integrations/mcp/call", json={"name": "mcp_x_tool", "arguments": {}})
    assert response.status_code == status
    assert manager.call.await_count == (1 if read_only else 0)
