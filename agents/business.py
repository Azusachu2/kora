"""商城业务系统工具：订单、退款、取消订单、人工工单。

配置 KORA_MALL_URL 和 KORA_MALL_TOKEN 后启用（docker compose 中指向 mall 服务，见 mall/app.py）。

- 查询工具（get_order、list_my_orders、get_refund_status）直接调用，只能查到当前用户自己的数据：
  用户身份由 Kora 鉴权后的 user_id 通过 X-Kora-User 传给商城，模型参数里没有用户字段。
- 动作工具（cancel_order、request_refund、create_ticket）只生成草稿：调用前做规则校验和业务预检
  （订单是否存在、状态是否允许、金额是否超过可退金额），用户确认后才执行。
- 执行时用草稿 ID 作为 Idempotency-Key；超时或连接中断时抛错，由 ActionService 标记“结果未知”，
  再按幂等键查询商城确认是否已经生效，不会盲目重试。
"""
from __future__ import annotations

import logging
import math
import os
from typing import TYPE_CHECKING, Any, Dict, Optional
from urllib.parse import quote

import httpx

from agents.actions import MODIFY, MONEY, NOTIFICATION, RuleContext
from agents.tools import AgentToolSpec, ToolCallError, make_tool

if TYPE_CHECKING:
    from agents.agent_orchestrator import Request

logger = logging.getLogger(__name__)

BUSINESS_TOOL_NAMES = ("get_order", "list_my_orders", "get_refund_status", "cancel_order", "request_refund",
                       "create_ticket")
_ORDER_ID = {"type": "string", "pattern": "^[A-Za-z0-9-]{3,40}$", "description": "订单号，例如 A12345"}
_STATUS_TEXT = {
    "zh": {"pending_payment": "待支付", "paid": "待发货", "shipped": "已发货", "delivered": "已签收",
           "cancelled": "已取消", "approved": "已通过", "pending_review": "审核中", "rejected": "已驳回",
           "refunded": "已退款", "open": "处理中", "closed": "已关闭"},
    "en": {"pending_payment": "awaiting payment", "paid": "paid, not shipped", "shipped": "shipped",
           "delivered": "delivered", "cancelled": "cancelled", "approved": "approved",
           "pending_review": "under review", "rejected": "rejected", "refunded": "refunded", "open": "open",
           "closed": "closed"},
}
_REFUNDABLE = {"paid", "shipped", "delivered"}
_CANCELLABLE = {"pending_payment", "paid"}


class MallOutcomeUnknown(Exception):
    """写请求可能已到达商城但没有拿到明确结果。"""


class MallClient:
    """商城 HTTP 客户端：服务 Token 鉴权，X-Kora-User 传递当前用户。"""

    def __init__(self, base_url: str, token: str, timeout_s: float = 8.0,
                 transport: Optional[httpx.AsyncBaseTransport] = None):
        self._client = httpx.AsyncClient(base_url=base_url.rstrip("/"), timeout=timeout_s, transport=transport,
                                         headers={"Authorization": f"Bearer {token}"})

    async def call(self, method: str, path: str, user_id: str, *, params: Optional[Dict[str, Any]] = None,
                   json: Optional[Dict[str, Any]] = None, idempotency_key: Optional[str] = None) -> httpx.Response:
        headers = {"X-Kora-User": user_id}
        if idempotency_key:
            headers["Idempotency-Key"] = idempotency_key
        return await self._client.request(method, path, params=params, json=json, headers=headers)

    async def close(self) -> None:
        await self._client.aclose()


def mall_from_env() -> Optional[MallClient]:
    url = os.getenv("KORA_MALL_URL", "").strip()
    if not url:
        return None
    token = os.getenv("KORA_MALL_TOKEN", "").strip()
    if not token:
        logger.warning("配置了 KORA_MALL_URL 但没有 KORA_MALL_TOKEN，商城业务工具不启用")
        return None
    try:
        timeout = float(os.getenv("KORA_MALL_TIMEOUT_S", "8"))
    except ValueError:
        timeout = 8.0
    return MallClient(url, token, timeout_s=timeout if math.isfinite(timeout) and timeout > 0 else 8.0)


# ── 结果映射 ──────────────────────────────────────────────────────────────────

def _fail(code: str, message: str) -> Dict[str, Any]:
    return {"success": False, "error_code": code, "error": message}


def _detail(body: Any) -> str:
    detail = body.get("detail") if isinstance(body, dict) else None
    if isinstance(detail, list):        # FastAPI 参数校验错误
        detail = "；".join(str(item.get("msg", item)) if isinstance(item, dict) else str(item) for item in detail)
    return str(detail or "商城系统返回错误")[:300]


def _json(resp: httpx.Response) -> Any:
    try:
        return resp.json()
    except ValueError:
        return {}


def _outcome(status: int, body: Any) -> Optional[Dict[str, Any]]:
    """把商城的写操作响应映射为工具结果；None 表示无法判断是否已生效。"""
    if 200 <= status < 300:
        return {"success": True, **(body if isinstance(body, dict) else {"data": body})}
    if status in (401, 403, 503):
        return _fail("unavailable", "商城系统凭证或配置不可用，操作没有提交")
    if status in (400, 422):
        return _fail("invalid_args", _detail(body))
    if status in (404, 409):
        return _fail("business_rejected", _detail(body))
    return None


def _label(record: Dict[str, Any], lang: str) -> Dict[str, Any]:
    texts = _STATUS_TEXT.get(lang) or _STATUS_TEXT["zh"]
    if isinstance(record.get("status"), str):
        record = {**record, "status_text": texts.get(record["status"], record["status"])}
    return record


# ── 查询 ──────────────────────────────────────────────────────────────────────

async def _read(client: MallClient, req: "Request", path: str, params: Optional[Dict[str, Any]] = None) -> Any:
    try:
        resp = await client.call("GET", path, req.user_id, params=params)
    except httpx.TimeoutException:
        return _fail("timeout", "商城系统查询超时")
    except httpx.HTTPError as ex:
        return _fail("upstream_error", f"商城系统暂时无法连接（{type(ex).__name__}）")
    if resp.status_code == 404:
        return None
    if resp.status_code >= 400:
        return _outcome(resp.status_code, _json(resp)) or _fail("upstream_error", f"商城系统返回 {resp.status_code}")
    return _json(resp)


async def _order(client: MallClient, req: "Request", order_id: str) -> Optional[Dict[str, Any]]:
    """预检用：订单不存在或不属于当前用户时返回 None；商城不可用时抛 ToolCallError。"""
    data = await _read(client, req, f"/orders/{quote(order_id, safe='')}")
    if isinstance(data, dict) and data.get("success") is False:
        raise ToolCallError(data["error_code"], data["error"])
    return data


def _not_found(order_id: str) -> str:
    return f"订单 {order_id} 不存在或不属于当前账号"


def build_business_tools(client: MallClient) -> Dict[str, AgentToolSpec]:
    """商城业务工具；allowed_agents 限定哪些角色能看到。"""

    async def get_order(req: "Request", args: Dict[str, Any]) -> Dict[str, Any]:
        data = await _read(client, req, f"/orders/{quote(args['order_id'], safe='')}")
        if data is None:
            return {"success": True, "found": False, "message": _not_found(args["order_id"])}
        if data.get("success") is False:
            return data
        return {"success": True, "found": True, "order": _label(data, req.language)}

    async def list_my_orders(req: "Request", args: Dict[str, Any]) -> Dict[str, Any]:
        data = await _read(client, req, "/orders", {"limit": args.get("limit", 5)})
        if data is None or data.get("success") is False:
            return data or _fail("upstream_error", "商城系统没有返回订单列表")
        return {"success": True, "orders": [_label(order, req.language) for order in data.get("orders", [])]}

    async def get_refund_status(req: "Request", args: Dict[str, Any]) -> Dict[str, Any]:
        if args.get("refund_id"):
            data = await _read(client, req, f"/refunds/{quote(args['refund_id'], safe='')}")
            if data is None:
                return {"success": True, "refunds": [], "message": "没有找到这笔退款记录"}
            if data.get("success") is False:
                return data
            refunds = [data]
        else:
            data = await _read(client, req, "/refunds", {"order_id": args["order_id"]} if args.get("order_id") else None)
            if data is None:
                return {"success": True, "refunds": [], "message": _not_found(args.get("order_id", ""))}
            if data.get("success") is False:
                return data
            refunds = data.get("refunds", [])
        return {"success": True, "refunds": [_label(item, req.language) for item in refunds],
                **({} if refunds else {"message": "没有退款记录"})}

    # ── 动作：预检、执行、核实 ──

    async def precheck_cancel(req: "Request", args: Dict[str, Any]) -> Optional[str]:
        order = await _order(client, req, args["order_id"])
        if order is None:
            return _not_found(args["order_id"])
        if order["status"] not in _CANCELLABLE:
            label = _STATUS_TEXT["zh"].get(order["status"], order["status"])
            return f"订单{label}，不能直接取消" + ("；可以申请退货退款" if order["status"] in _REFUNDABLE else "")
        return None

    async def precheck_refund(req: "Request", args: Dict[str, Any]) -> Optional[str]:
        order = await _order(client, req, args["order_id"])
        if order is None:
            return _not_found(args["order_id"])
        if order["status"] not in _REFUNDABLE:
            return f"订单{_STATUS_TEXT['zh'].get(order['status'], order['status'])}，不能申请退款"
        refundable = float(order.get("refundable_amount") or 0)
        if refundable <= 0:
            return "该订单已没有可退金额（已全额退款或超过售后期）"
        if args["amount"] > refundable + 1e-9:
            return f"退款金额超过可退金额，该订单最多可退 {refundable:g} 元"
        return None

    async def precheck_ticket(req: "Request", args: Dict[str, Any]) -> Optional[str]:
        if args.get("order_id") and await _order(client, req, args["order_id"]) is None:
            return _not_found(args["order_id"])
        return None

    async def write(req: "Request", path: str, body: Dict[str, Any]) -> Dict[str, Any]:
        if not req.idempotency_key:
            return _fail("confirmation_unavailable", "缺少幂等键，只能在用户确认后执行")
        try:
            resp = await client.call("POST", path, req.user_id, json=body, idempotency_key=req.idempotency_key)
        except (httpx.ConnectError, httpx.ConnectTimeout):
            # 连接都没建立，请求没有发出。
            return _fail("upstream_error", "商城系统无法连接，操作没有提交")
        # 读超时、连接中断等异常不在这里吞掉：请求可能已生效，交给 ActionService 标记结果未知并核实。
        result = _outcome(resp.status_code, _json(resp))
        if result is None:
            raise MallOutcomeUnknown(f"商城系统返回 {resp.status_code}")
        return _label(result, req.language) if result.get("success") else result

    async def cancel_order(req: "Request", args: Dict[str, Any]) -> Dict[str, Any]:
        return await write(req, f"/orders/{quote(args['order_id'], safe='')}/cancel", {"reason": args.get("reason", "")})

    async def request_refund(req: "Request", args: Dict[str, Any]) -> Dict[str, Any]:
        return await write(req, "/refunds", {"order_id": args["order_id"], "amount": args["amount"],
                                             "reason": args.get("reason", "")})

    async def create_ticket(req: "Request", args: Dict[str, Any]) -> Dict[str, Any]:
        return await write(req, "/tickets", {key: args[key] for key in ("subject", "summary", "priority", "order_id")
                                             if args.get(key) is not None})

    async def verify(req: "Request", args: Dict[str, Any]) -> Dict[str, Any]:
        resp = await client.call("GET", f"/requests/{quote(req.idempotency_key or '', safe='')}", req.user_id)
        resp.raise_for_status()
        data = resp.json()
        if not data.get("found"):
            return {"found": False}
        result = _outcome(int(data["status_code"]), data.get("response"))
        return {"found": True, "result": result or _fail("upstream_error", f"商城系统记录的状态码 {data['status_code']}")}

    def refund_cents(ctx: RuleContext, args: Dict[str, Any]) -> Optional[str]:
        amount = args.get("amount")
        if isinstance(amount, (int, float)) and abs(round(amount, 2) - amount) > 1e-9:
            return "退款金额最多保留两位小数"
        return None

    readers = ("general", "billing")
    return {
        "get_order": make_tool(
            "get_order",
            "按订单号查询当前用户的订单：状态、商品、金额、可退金额和物流。只能查到当前用户自己的订单。",
            {"order_id": _ORDER_ID},
            get_order,
            required=["order_id"],
            retry_safe=True,
            allowed_agents=readers,
            returns={"found": "是否找到；false 表示订单不存在或不属于当前用户",
                     "order": "订单详情，含 status_text、items、paid_amount、refundable_amount、logistics"},
        ),
        "list_my_orders": make_tool(
            "list_my_orders",
            "列出当前用户最近的订单；用户没给订单号时用来确认是哪一单。",
            {"limit": {"type": "integer", "minimum": 1, "maximum": 10, "description": "返回条数，默认 5"}},
            list_my_orders,
            retry_safe=True,
            allowed_agents=readers,
            returns={"orders": "订单列表，按下单时间倒序"},
        ),
        "get_refund_status": make_tool(
            "get_refund_status",
            "查询当前用户的退款记录和进度；可按订单号或退款单号查询，都不给时返回最近的退款。",
            {"order_id": _ORDER_ID,
             "refund_id": {"type": "string", "pattern": "^[A-Za-z0-9-]{3,40}$", "description": "退款单号"}},
            get_refund_status,
            retry_safe=True,
            allowed_agents=readers,
            returns={"refunds": "退款记录，含 amount、status_text、created_at"},
        ),
        "cancel_order": make_tool(
            "cancel_order",
            "为当前用户取消未发货的订单（待支付或待发货），已付款项原路退回。"
            "只在用户明确要求取消时调用，先用 get_order 确认状态；调用只生成待确认草稿，用户确认后才执行。",
            {"order_id": _ORDER_ID,
             "reason": {"type": "string", "maxLength": 200, "description": "用户说明的取消原因"}},
            cancel_order,
            required=["order_id"],
            retry_safe=False,
            allowed_agents=readers,
            risk_categories=(MODIFY,),
            confirm_text={"zh": "取消订单 {order_id}（已付款项原路退回）",
                          "en": "Cancel order {order_id} (any payment is refunded to the original method)"},
            precheck=precheck_cancel,
            verify=verify,
            returns={"pending_confirmation": "调用后只生成草稿，未执行"},
        ),
        "request_refund": make_tool(
            "request_refund",
            "为当前用户的订单提交退款申请，金额不能超过可退金额；未发货订单直接退款，已发货或已签收的进入商城审核。"
            "只在用户明确要求退款时调用，先用 get_order 确认可退金额；调用只生成待确认草稿，用户确认后才提交。",
            {"order_id": _ORDER_ID,
             "amount": {"type": "number", "exclusiveMinimum": 0, "description": "退款金额（元）"},
             "reason": {"type": "string", "maxLength": 200, "description": "用户说明的退款原因"}},
            request_refund,
            required=["order_id", "amount"],
            retry_safe=False,
            allowed_agents=readers,
            risk_categories=(MONEY,),
            rules=(refund_cents,),
            confirm_text={"zh": "为订单 {order_id} 申请退款 {amount:g} 元",
                          "en": "Request a refund of ¥{amount:g} for order {order_id}"},
            precheck=precheck_refund,
            verify=verify,
            returns={"pending_confirmation": "调用后只生成草稿，未执行"},
        ),
        "create_ticket": make_tool(
            "create_ticket",
            "提交人工客服工单，人工客服按工单跟进；调用只生成待确认草稿，用户确认后才提交。",
            {"subject": {"type": "string", "minLength": 1, "maxLength": 120, "description": "工单标题"},
             "summary": {"type": "string", "minLength": 1, "maxLength": 2000, "description": "问题摘要"},
             "priority": {"type": "string", "enum": ["normal", "urgent"], "description": "优先级"},
             "order_id": _ORDER_ID},
            create_ticket,
            required=["subject", "summary"],
            retry_safe=False,
            allowed_agents=("escalation",),
            risk_categories=(NOTIFICATION,),
            confirm_text={"zh": "提交人工工单：{subject}", "en": "Open a support ticket: {subject}"},
            precheck=precheck_ticket,
            verify=verify,
            returns={"pending_confirmation": "调用后只生成草稿，未执行"},
        ),
    }
