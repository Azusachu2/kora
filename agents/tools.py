"""Agent 工具定义与实现。

所有 Agent 工具集中在这里，编排器只负责：
  1. 根据 Agent 类型暴露工具白名单
  2. 执行 LLM 返回的 tool_use
  3. 将工具结果回传给 LLM

工具本身保持确定性、可测试，并明确区分：
  - 当前请求分析
  - 技术排障建议
  - 账单字段核验
  - 人工升级摘要
  - 共享知识库 RAG

订单、退款、工单等业务系统工具在 agents/business.py，配置了商城服务地址时才启用。
"""

from __future__ import annotations

import asyncio
import json
from dataclasses import dataclass
from typing import Any, Awaitable, Callable, Dict, List, Optional, TYPE_CHECKING, Union, Tuple

from agents.actions import MODIFY, RISK_CATEGORIES, ActionRule

if TYPE_CHECKING:
    from agents.agent_orchestrator import Request


AgentToolHandler = Callable[["Request", Dict[str, Any]], Union[Any, Awaitable[Any]]]
# 生成草稿前的业务预检：返回 None 通过，返回字符串为拒绝原因（例如订单已发货不能取消）。
ActionPrecheck = Callable[["Request", Dict[str, Any]], Awaitable[Optional[str]]]
# 执行结果核实：按 req.idempotency_key 向业务系统查询，返回 {"found": bool, "result": 执行结果}。
ActionVerifier = Callable[["Request", Dict[str, Any]], Awaitable[Dict[str, Any]]]

# 工具调用失败时 tool_result 中的 error_code；模型、轨迹和监控都按这些类别处理。
TOOL_ERROR_CODES: Dict[str, str] = {
    "not_allowed": "工具不在当前角色的白名单中",
    "invalid_args": "参数不符合 JSON Schema 或工具要求",
    "rule_violation": "调用前规则校验未通过",
    "duplicate": "同一请求内重复的动作",
    "confirmation_unavailable": "当前入口没有二次确认通道，高风险动作不能执行",
    "limit_exceeded": "超过单次回复或单轮的工具调用上限，未执行",
    "repeated_failure": "同一工具本轮已连续失败，停止再调",
    "timeout": "执行超时",
    "circuit_open": "工具熔断中，暂时不可用",
    "unavailable": "工具未初始化或依赖不可用",
    "not_found": "工具不存在",
    "upstream_error": "外部服务或检索失败",
    "business_rejected": "业务系统按订单状态、金额或归属拒绝",
    "tool_error": "工具返回失败，未细分原因",
}
# 出现这些错误时，本轮不应再调用同一工具。
STOP_CALLING_CODES = frozenset({"not_allowed", "rule_violation", "business_rejected", "duplicate",
                                "confirmation_unavailable", "limit_exceeded", "repeated_failure", "unavailable",
                                "not_found"})


class ToolCallError(Exception):
    """执行器拒绝或中止一次工具调用；code 取自 TOOL_ERROR_CODES。"""

    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code if code in TOOL_ERROR_CODES else "tool_error"
        self.message = message


def tool_definition(spec: "AgentToolSpec") -> Dict[str, Any]:
    """发给模型的工具定义：描述后附上返回字段说明。"""
    description = spec.description
    if spec.returns:
        description += " 返回字段：" + "；".join(f"{key}（{meaning}）" for key, meaning in spec.returns.items()) + "。"
    return {"name": spec.name, "description": description, "input_schema": spec.input_schema}


@dataclass(frozen=True)
class AgentToolSpec:
    """Agent 可见工具的定义和执行函数。

    retry_safe=False 的工具是动作工具，必须至少有一个风险类别（未声明时记为 modify），
    Agent 调用时只生成待确认草稿，用户确认后才执行，见 agents/actions.py。
    rules 在调用前校验参数，返回字符串即拒绝。
    confirm_text 是给用户看的操作说明模板，按语言提供，例如
    {"zh": "退款 {amount} 元（订单 {order_id}）", "en": "Refund {amount} for order {order_id}"}；
    可用参数名、{params}（全部参数）和 {tool} 占位。未提供时显示“工具名（参数）”。
    returns 说明成功时返回的字段 {字段名: 含义}，会附在发给模型的工具描述里；
    失败时统一返回 {"success": false, "error_code": TOOL_ERROR_CODES 中的值, "error": 说明}。
    需要网络或磁盘 I/O 的 handler 必须是 async，才受 KORA_TOOL_TIMEOUT_S 超时约束；同步 handler 只做纯计算。
    precheck 只用于动作工具：规则校验通过后、生成草稿前查询业务系统，状态或金额不满足时不生成草稿。
    verify 只用于动作工具：执行抛错（超时、连接中断）时按幂等键查询业务系统，确认是否已经执行。
    """

    name: str
    description: str
    input_schema: Dict[str, Any]
    handler: AgentToolHandler
    allowed_agents: Optional[Tuple[str, ...]] = None
    retry_safe: bool = True
    risk_categories: Tuple[str, ...] = ()
    rules: Tuple[ActionRule, ...] = ()
    confirm_text: Optional[Dict[str, str]] = None
    returns: Optional[Dict[str, str]] = None
    precheck: Optional[ActionPrecheck] = None
    verify: Optional[ActionVerifier] = None

    def __post_init__(self):
        if self.returns is not None:
            if not isinstance(self.returns, dict) or not all(
                    isinstance(k, str) and isinstance(v, str) and v for k, v in self.returns.items()):
                raise ValueError(f"工具 {self.name} 的 returns 必须是 {{字段名: 含义}}")
            object.__setattr__(self, "returns", dict(self.returns))
        if self.confirm_text is not None:
            if not isinstance(self.confirm_text, dict) or not all(
                    isinstance(k, str) and isinstance(v, str) and v for k, v in self.confirm_text.items()):
                raise ValueError(f"工具 {self.name} 的 confirm_text 必须是 {{语言: 非空模板}}")
            object.__setattr__(self, "confirm_text", dict(self.confirm_text))
        categories = tuple(dict.fromkeys(self.risk_categories))
        unknown = set(categories) - RISK_CATEGORIES
        if unknown:
            raise ValueError(f"工具 {self.name} 含未知风险类别: {sorted(unknown)}")
        if categories and self.retry_safe:
            raise ValueError(f"工具 {self.name} 声明了风险类别，不能标记为 retry_safe=True")
        if self.retry_safe and (self.precheck or self.verify):
            raise ValueError(f"工具 {self.name} 是只读工具，不需要 precheck / verify")
        if not self.retry_safe and not categories:
            categories = (MODIFY,)
        object.__setattr__(self, "risk_categories", categories)
        object.__setattr__(self, "rules", tuple(self.rules))


async def precheck_action(spec: "AgentToolSpec", req: "Request", args: Dict[str, Any], timeout_s: float) -> None:
    """生成草稿前的业务预检；不通过时抛 ToolCallError，不生成草稿。"""
    if spec.precheck is None:
        return
    try:
        message = await asyncio.wait_for(spec.precheck(req, dict(args)), timeout_s)
    except ToolCallError:
        raise
    except asyncio.TimeoutError:
        raise ToolCallError("timeout", "业务系统预检超时，未生成草稿") from None
    except Exception as ex:
        raise ToolCallError("upstream_error", f"业务系统预检失败（{type(ex).__name__}），未生成草稿") from None
    if message:
        raise ToolCallError("business_rejected", str(message)[:200])


def make_tool(
    name: str,
    description: str,
    properties: Dict[str, Any],
    handler: AgentToolHandler,
    required: Optional[List[str]] = None,
    *,
    retry_safe: bool,
    allowed_agents: Optional[Tuple[str, ...]] = None,
    risk_categories: Tuple[str, ...] = (),
    rules: Tuple[ActionRule, ...] = (),
    confirm_text: Optional[Dict[str, str]] = None,
    returns: Optional[Dict[str, str]] = None,
    precheck: Optional[ActionPrecheck] = None,
    verify: Optional[ActionVerifier] = None,
) -> AgentToolSpec:
    """创建带 JSON Schema 的 Agent 工具。

    retry_safe 必须显式声明：只读查询/纯计算工具传 True；
    会修改外部数据的动作工具传 False，并用 risk_categories 标明资金、权限、通知、
    生产环境、删除或修改，用 confirm_text 提供给用户看的操作说明。
    动作工具只会生成待确认草稿，用户确认后才执行。
    """
    return AgentToolSpec(
        name=name,
        description=description,
        input_schema={
            "type": "object",
            "properties": properties,
            "required": required or [],
            "additionalProperties": False,
        },
        handler=handler,
        allowed_agents=allowed_agents,
        retry_safe=retry_safe,
        risk_categories=tuple(risk_categories),
        rules=tuple(rules),
        confirm_text=confirm_text,
        returns=returns,
        precheck=precheck,
        verify=verify,
    )


def inspect_request_context(req: Request, args: Dict[str, Any]) -> Dict[str, Any]:
    """通用客服工具：返回脱敏后的当前请求快照。"""
    return {
        "intent": req.intent.value if req.intent else None,
        "intent_group": req.intent_group,
        "urgency": req.urgency.name if req.urgency else None,
        "intent_confidence": round(req.intent_confidence, 4),
        "entities": req.entities or {},
        "context_available": bool(req.context),
        "requested_focus": str(args.get("focus", "general"))[:40],
    }


def suggest_required_fields(req: Request, args: Dict[str, Any]) -> Dict[str, Any]:
    """通用客服工具：按业务类型计算下一轮只需询问的字段。"""
    intent = req.intent.value if req.intent else "other"
    fields: List[str] = []
    if intent in {"order_status", "logistics"}:
        fields = ["订单号或下单时间"]
    elif intent in {"account", "account_security"}:
        fields = ["登录方式或账号标识", "问题发生时间"]
    elif intent in {"complaint", "request"}:
        fields = ["事件时间", "期望处理方式"]
    elif intent == "other":
        fields = ["希望解决的具体问题"]
    return {
        "intent": intent,
        "required_fields": fields,
        "known_entities": req.entities or {},
    }


def lookup_error_code(req: Request, args: Dict[str, Any]) -> Dict[str, Any]:
    """技术工具：解释常见错误码的排查方向，不声称读取了服务端日志。"""
    code = str(args.get("error_code", "")).upper().strip()
    mapping = {
        "401": ("认证失败", ["确认 Token/API Key 是否过期", "确认请求时间戳和签名", "确认账号登录状态"]),
        "403": ("权限不足", ["确认账号或套餐权限", "确认资源权限和 IP 白名单"]),
        "404": ("资源或路径不存在", ["确认接口路径和环境", "确认资源标识是否正确"]),
        "500": ("服务端处理异常", ["记录 request_id 和发生时间", "检查依赖服务、参数格式和服务端日志"]),
    }
    meaning, steps = mapping.get(
        code,
        ("暂未识别的错误码", ["补充完整错误信息、发生时间和运行环境"]),
    )
    return {
        "error_code": code,
        "meaning": meaning,
        "next_steps": steps,
        "server_log_checked": False,
    }


def build_diagnostic_plan(req: Request, args: Dict[str, Any]) -> Dict[str, Any]:
    """技术工具：生成低风险排障顺序。"""
    environment = str(args.get("environment", "unknown"))[:80]
    reproduced = bool(args.get("reproduced", False))
    steps = [
        "复现并记录完整错误信息",
        "确认网络、DNS、代理和证书",
        "确认版本、配置和权限",
    ]
    if reproduced:
        steps.append("用最小请求复现并记录 request_id")
    return {
        "environment": environment,
        "reproduced": reproduced,
        "diagnostic_steps": steps,
    }


def check_billing_fields(req: Request, args: Dict[str, Any]) -> Dict[str, Any]:
    """账单工具：检查必要核验字段是否齐全。"""
    fields = {
        "order_id": bool(req.entities.get("order_id")),
        "amount": bool(req.entities.get("amount")),
        "date": bool(req.entities.get("date")),
        "payment_channel": bool(args.get("payment_channel")),
    }
    return {
        "fields": fields,
        "missing_fields": [name for name, present in fields.items() if not present],
        "can_confirm_refund": False,
        "reason": "当前工具只做字段检查，不连接订单或支付系统",
    }


def compare_amounts(req: Request, args: Dict[str, Any]) -> Dict[str, Any]:
    """账单工具：只做用户明确提供金额之间的算术。"""
    try:
        first = float(args["amount_a"])
        second = float(args["amount_b"])
    except (KeyError, TypeError, ValueError):
        return {"success": False, "error_code": "invalid_args", "error": "amount_a 和 amount_b 必须是数字"}
    return {
        "success": True,
        "amount_a": first,
        "amount_b": second,
        "difference": round(first - second, 2),
        "interpretation": "仅表示金额差值，不代表重复扣款或退款结论",
    }


def create_handoff_summary(req: Request, args: Dict[str, Any]) -> Dict[str, Any]:
    """升级工具：生成可交给人工客服的结构化摘要。"""
    return {
        "request_id": req.request_id,
        "reason": str(args.get("reason", "需要人工客服继续核验"))[:120],
        "intent": req.intent.value if req.intent else "unknown",
        "urgency": req.urgency.name if req.urgency else "UNKNOWN",
        "entities": req.entities or {},
        "sensitive_data_required": False,
    }


def build_shared_rag_tools(tool_manager: Any) -> Dict[str, AgentToolSpec]:
    """构建所有 Agent 可共享的 RAG 工具。"""

    async def search_knowledge_base(req: Request, args: Dict[str, Any]) -> Dict[str, Any]:
        query = str(args.get("query") or req.message or "").strip()
        top_k = args.get("top_k", 5)
        if not query:
            return {"success": False, "error_code": "invalid_args", "error": "query 不能为空", "results": []}
        if tool_manager is None:
            return {"success": False, "error_code": "unavailable", "error": "RAG 工具未初始化", "results": []}

        result = await tool_manager.search_with_rewrite(
            "knowledge_search",
            query,
            top_k=top_k,
        )
        if not getattr(result, "success", False):
            return {
                "success": False,
                "query": query,
                "error_code": getattr(result, "error_code", None) or "upstream_error",
                "error": getattr(result, "error", "知识库检索失败"),
                "results": [],
                "reranked": False,
            }

        return {
            "success": True,
            "query": query,
            "top_k": top_k,
            **({} if result.data else {"message": "知识库中没有找到相关资料，请如实说明，不要编造政策。"}),
            "results": result.data,
            "cached": bool(getattr(result, "cached", False)),
            "reranked": bool(getattr(result, "reranked", False)),
        }

    return {
        "search_knowledge_base": make_tool(
            "search_knowledge_base",
            "检索知识库并返回最相关的文档片段；可用于通用、技术、账单和升级场景。",
            {
                "query": {"type": "string", "minLength": 1, "maxLength": 2000, "description": "用户问题或检索关键词"},
                "top_k": {"type": "integer", "minimum": 1, "maximum": 20, "description": "返回结果条数"},
            },
            search_knowledge_base,
            required=["query"],
            retry_safe=True,
            returns={"results": "文档片段列表，含 title、content、score；为空表示知识库没有相关资料",
                     "cached": "是否命中缓存", "reranked": "是否经过重排"},
        )
    }


def general_tools() -> Dict[str, AgentToolSpec]:
    return {
        "inspect_request_context": make_tool(
            "inspect_request_context",
            "查看当前请求的意图、紧急度、实体和上下文可用性；不查询外部业务系统。",
            {"focus": {"type": "string", "description": "希望关注的业务方向"}},
            inspect_request_context,
            retry_safe=True,
            returns={"intent": "意图", "urgency": "紧急度", "entities": "已提取的订单号、金额等实体",
                     "context_available": "是否有历史上下文"},
        ),
        "suggest_required_fields": make_tool(
            "suggest_required_fields",
            "根据当前意图建议下一轮只需向用户补充的字段。",
            {},
            suggest_required_fields,
            retry_safe=True,
            returns={"required_fields": "建议向用户补充的字段，可能为空", "known_entities": "已知实体"},
        ),
    }


def technical_tools() -> Dict[str, AgentToolSpec]:
    return {
        "lookup_error_code": make_tool(
            "lookup_error_code",
            "解释常见 HTTP 错误码的可能含义和低风险排查方向；不会读取服务端日志。",
            {"error_code": {"type": "string", "description": "例如 401、403、500"}},
            lookup_error_code,
            required=["error_code"],
            retry_safe=True,
            returns={"meaning": "错误码含义", "next_steps": "低风险排查方向",
                     "server_log_checked": "固定为 false，表示没有查看服务端日志"},
        ),
        "build_diagnostic_plan": make_tool(
            "build_diagnostic_plan",
            "根据运行环境和是否可复现生成排障顺序，不执行修改配置等操作。",
            {
                "environment": {"type": "string", "description": "App、浏览器、服务端或 Docker 等"},
                "reproduced": {"type": "boolean", "description": "问题是否可以稳定复现"},
            },
            build_diagnostic_plan,
            required=["environment", "reproduced"],
            retry_safe=True,
            returns={"diagnostic_steps": "按风险从低到高排列的排障步骤"},
        ),
    }


def billing_tools() -> Dict[str, AgentToolSpec]:
    return {
        "check_billing_fields": make_tool(
            "check_billing_fields",
            "检查账单核验字段是否齐全；不连接订单、支付或退款系统。",
            {"payment_channel": {"type": "string", "description": "支付渠道，例如微信、支付宝、银行卡"}},
            check_billing_fields,
            retry_safe=True,
            returns={"fields": "各核验字段是否已提供", "missing_fields": "还缺的字段",
                     "can_confirm_refund": "固定为 false，本工具不能确认退款"},
        ),
        "compare_amounts": make_tool(
            "compare_amounts",
            "计算用户明确提供的两笔金额差值；不判断是否重复扣款，也不执行退款。",
            {
                "amount_a": {"type": "number", "description": "第一笔金额"},
                "amount_b": {"type": "number", "description": "第二笔金额"},
            },
            compare_amounts,
            required=["amount_a", "amount_b"],
            retry_safe=True,
            returns={"difference": "amount_a 减 amount_b 的差值", "interpretation": "差值的含义边界"},
        ),
    }


async def withdraw_pending_actions(req: Request, args: Dict[str, Any]) -> Dict[str, Any]:
    """撤回本会话之前生成、尚未确认的草稿；只取消，不执行任何业务操作。"""
    if req.withdraw_action_drafts is None:
        return {"success": False, "error_code": "unavailable", "error": "当前入口不能撤回草稿"}
    withdrawn = await req.withdraw_action_drafts(args.get("tool_name"), args.get("order_id"))
    req.withdrawn_drafts.extend(withdrawn)
    return {
        "success": True,
        "withdrawn": [draft["summary"] for draft in withdrawn],
        "message": ("这些操作已撤回，不会执行。" if withdrawn else "没有符合条件、仍在等待确认的操作。")
                   + "不要再让用户确认已撤回的操作。",
    }


def withdraw_tools() -> Dict[str, AgentToolSpec]:
    """本会话有待确认草稿时才给模型的工具。

    它改变的只是草稿状态，而且只能往“不执行”的方向改，效果等同用户点“放弃”，
    所以不走二次确认（retry_safe=True）；重复调用不会撤回第二次。
    """
    return {
        "withdraw_pending_actions": make_tool(
            "withdraw_pending_actions",
            "撤回本会话中之前生成、用户尚未确认的操作草稿（退款、取消订单、工单等）。"
            "用户改变主意时调用：不退了、不取消了、不用转人工了；要改金额或改订单时，先撤回旧草稿再生成新草稿。"
            "只撤回，不执行任何操作。用户只是询问进度或政策时不要调用。",
            {
                "tool_name": {"type": "string", "maxLength": 64,
                              "description": "只撤回这种操作，例如 request_refund、cancel_order；不填表示不限"},
                "order_id": {"type": "string", "pattern": "^[A-Za-z0-9-]{3,40}$",
                             "description": "只撤回这个订单的操作；不填表示不限"},
            },
            withdraw_pending_actions,
            retry_safe=True,
            returns={"withdrawn": "已撤回的操作说明，为空表示没有可撤回的"},
        ),
    }


def escalation_tools() -> Dict[str, AgentToolSpec]:
    return {
        "create_handoff_summary": make_tool(
            "create_handoff_summary",
            "生成交给人工客服的结构化交接摘要，不会创建真实工单。",
            {"reason": {"type": "string", "description": "需要升级的原因"}},
            create_handoff_summary,
            retry_safe=True,
            returns={"reason": "升级原因", "intent": "意图", "urgency": "紧急度", "entities": "已知实体"},
        ),
    }
