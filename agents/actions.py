"""高风险动作：调用前规则校验、待确认草稿、用户确认后执行。

涉及资金、权限、通知、生产环境、删除、修改的工具，Agent 最多生成草稿：
  1. 执行器先做 JSON Schema 和规则校验，不通过直接拒绝，不生成草稿；
  2. 通过后把工具名、参数和工具定义指纹保存为 Redis 草稿，handler 不会被调用；
  3. 只有草稿所属用户调用 POST /actions/{draft_id}/confirm 才会执行，执行前再校验一次规则。

Agent 没有任何确认工具，模型输出也无法把草稿变成已确认；确认只来自独立的 HTTP 请求。
"""
from __future__ import annotations

import asyncio
import hashlib
import inspect
import json
import math
import os
import re
import secrets
import time
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Callable, Dict, Iterator, List, Optional, Tuple

from core import language

MONEY, PERMISSION, NOTIFICATION, PRODUCTION, DELETE, MODIFY = (
    "money", "permission", "notification", "production", "delete", "modify")
RISK_CATEGORIES = frozenset({MONEY, PERMISSION, NOTIFICATION, PRODUCTION, DELETE, MODIFY})
# 这些类别连草稿都只允许管理员发起，确认时同样要求管理员身份。
ADMIN_ONLY = frozenset({PERMISSION, PRODUCTION})
CATEGORY_LABELS = {MONEY: "资金", PERMISSION: "权限", NOTIFICATION: "通知",
                   PRODUCTION: "生产环境", DELETE: "删除", MODIFY: "修改"}

MAX_ARGS_CHARS = 8000
MAX_RESULT_CHARS = 4000
DECIDED_TTL_S = 7 * 86400
EXECUTE_TIMEOUT_S = 30
VERIFY_TIMEOUT_S = 10
_DRAFT_ID = re.compile(r"act_[A-Za-z0-9_-]{16,64}")


def _env_number(name: str, default: float) -> float:
    try:
        value = float(os.getenv(name, str(default)))
    except (TypeError, ValueError):
        return default
    return value if math.isfinite(value) and value > 0 else default


def draft_ttl_s() -> int:
    return int(_env_number("KORA_ACTION_DRAFT_TTL_S", 900))


def max_amount() -> float:
    return _env_number("KORA_ACTION_MAX_AMOUNT", 5000)


def max_drafts_per_request() -> int:
    return int(_env_number("KORA_ACTION_MAX_DRAFTS_PER_REQUEST", 3))


# ── 规则校验 ──────────────────────────────────────────────────────────────────

@dataclass(frozen=True)
class RuleContext:
    """规则函数可见的调用上下文。phase 为 draft（生成草稿前）或 execute（确认执行前）。"""
    user_id: str
    role: Optional[str]
    agent_type: str
    phase: str
    drafts_in_request: int = 0


# 规则返回 None 表示通过，返回字符串表示拒绝原因。
ActionRule = Callable[[RuleContext, Dict[str, Any]], Optional[str]]


def requires_confirmation(spec: Any) -> bool:
    """非只读或声明了风险类别的工具都必须经用户确认后执行。"""
    return not spec.retry_safe or bool(spec.risk_categories)


def check_rules(spec: Any, args: Dict[str, Any], ctx: RuleContext) -> List[str]:
    """返回全部违规原因；空列表表示通过。规则自身抛错按不通过处理。"""
    violations: List[str] = []
    if requires_confirmation(spec):
        violations.extend(_category_violations(spec, args, ctx))
    for rule in spec.rules:
        try:
            message = rule(ctx, args)
        except Exception as ex:
            message = f"规则 {getattr(rule, '__name__', 'rule')} 校验异常（{type(ex).__name__}），按不通过处理"
        if message:
            violations.append(str(message)[:200])
    return violations


def _category_violations(spec: Any, args: Dict[str, Any], ctx: RuleContext) -> Iterator[str]:
    categories = set(spec.risk_categories)
    try:
        encoded = json.dumps(args, ensure_ascii=False, sort_keys=True, allow_nan=False)
    except (TypeError, ValueError):
        yield "动作参数必须是有效 JSON"
        return
    if len(encoded) > MAX_ARGS_CHARS:
        yield f"动作参数超过 {MAX_ARGS_CHARS} 字符上限"
    if ctx.phase == "draft" and ctx.drafts_in_request >= max_drafts_per_request():
        yield f"单次请求最多生成 {max_drafts_per_request()} 个待确认动作"
    admin_only = categories & ADMIN_ONLY
    if admin_only and ctx.role != "admin":
        labels = "、".join(CATEGORY_LABELS[c] for c in sorted(admin_only))
        yield f"{labels}类动作只能由管理员发起和确认，请转人工处理"
    if MONEY in categories:
        amounts = list(_amount_fields(args))
        if not amounts:
            yield "资金类动作必须给出明确的金额字段（amount 或 *_amount）"
        limit = max_amount()
        for key, value in amounts:
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
                yield f"金额字段 {key} 必须是大于 0 的数字"
            elif value > limit:
                yield f"金额 {value:g} 超过自动处理上限 {limit:g}，需要人工审核"


def _amount_fields(value: Any, path: str = "") -> Iterator[Tuple[str, Any]]:
    if isinstance(value, dict):
        for key, child in value.items():
            name = f"{path}.{key}" if path else str(key)
            if str(key) == "amount" or str(key).endswith("_amount"):
                yield name, child
            else:
                yield from _amount_fields(child, name)
    elif isinstance(value, list):
        for index, child in enumerate(value):
            yield from _amount_fields(child, f"{path}[{index}]")


def tool_fingerprint(spec: Any) -> str:
    """工具定义指纹；草稿生成后工具定义变化则拒绝执行。"""
    payload = json.dumps([spec.name, spec.input_schema, sorted(spec.risk_categories), spec.retry_safe],
                         sort_keys=True, ensure_ascii=True, default=str)
    return hashlib.sha256(payload.encode()).hexdigest()


def _display_value(value: Any) -> Any:
    """数字原样保留（模板可写 {amount:.2f}），其余转成不超过 80 字符的文字。"""
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return value
    text = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)
    return text if len(text) <= 80 else text[:79] + "…"


def format_params(args: Dict[str, Any], lang: str = language.DEFAULT) -> str:
    if not args:
        return language.text("action_no_params", lang)
    return language.text("action_params_separator", lang).join(
        language.text("action_param", lang, name=key, value=_display_value(value)) for key, value in args.items())


def summarize(spec: Any, args: Dict[str, Any], lang: str = language.DEFAULT) -> str:
    """由工具定义和参数确定性生成给用户看的说明，不使用模型文字，避免展示与实际执行不一致。

    优先用工具的 confirm_text 模板；没有模板或模板缺少参数时，显示“工具名（参数）”。
    """
    values: Dict[str, Any] = {"tool": spec.name, "params": format_params(args, lang)}
    values.update({key: _display_value(value) for key, value in args.items()})
    templates = getattr(spec, "confirm_text", None) or {}
    template = templates.get(lang) or templates.get(language.DEFAULT)
    if template:
        try:
            return template.format_map(values)
        except (KeyError, IndexError, ValueError, AttributeError):
            pass
    return language.text("action_fallback", lang, tool=spec.name, params=values["params"])


def public_view(draft: Dict[str, Any]) -> Dict[str, Any]:
    """返回给用户的草稿视图，不含指纹、去重键等内部字段。"""
    def iso(ts):
        return datetime.fromtimestamp(ts).isoformat(timespec="seconds") if ts else None
    return {
        "draft_id": draft["draft_id"],
        "status": draft["status"],
        "tool_name": draft["tool_name"],
        "risk_categories": list(draft["risk_categories"]),
        "summary": draft["summary"],
        "args": draft["args"],
        "created_at": iso(draft.get("created_at")),
        "expires_at": iso(draft.get("expires_at")),
        "decided_at": iso(draft.get("decided_at")),
        "verified_at": iso(draft.get("verified_at")),
        "withdrawn": bool(draft.get("withdrawn")),
        "result": draft.get("result"),
        "error": draft.get("error"),
    }


def pending_notice(drafts: List[Dict[str, Any]], lang: str = language.DEFAULT) -> str:
    """附加在回复末尾的固定提示，保证用户看到“尚未执行”，不依赖模型措辞。"""
    if not drafts:
        return ""
    items = language.text("pending_items_separator", lang).join(d["summary"] for d in drafts)
    return "\n\n" + language.text("pending_actions", lang, minutes=max(1, draft_ttl_s() // 60), items=items)


# 草稿说明末尾的括注写的是执行后的效果（如“已付款项原路退回”），撤回时不会发生，提示里去掉。
_EFFECT_NOTE = re.compile(r"\s*[（(][^（）()]*[）)]\s*$")


def withdrawn_notice(drafts: List[Dict[str, Any]], lang: str = language.DEFAULT) -> str:
    """撤回草稿后附加的固定提示，保证用户知道哪些操作不会再执行。"""
    if not drafts:
        return ""
    items = language.text("pending_items_separator", lang).join(
        _EFFECT_NOTE.sub("", d["summary"]) or d["summary"] for d in drafts)
    return "\n\n" + language.text("withdrawn_actions", lang, items=items)


def unique_drafts(drafts: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    return list({d["draft_id"]: d for d in drafts}.values())


# ── 草稿存储 ──────────────────────────────────────────────────────────────────

class ActionError(Exception):
    def __init__(self, status_code: int, message: str, draft: Optional[Dict[str, Any]] = None):
        super().__init__(message)
        self.status_code = status_code
        self.message = message
        self.draft = draft


def _audit_fields(draft: Dict[str, Any], **extra: Any) -> Dict[str, Any]:
    return {"draft_id": draft["draft_id"], "tool": draft["tool_name"], "risk_categories": draft["risk_categories"],
            "user_id": draft["user_id"], "conv_id": draft["conv_id"], "request_id": draft["request_id"],
            "agent_type": draft["agent_type"], **extra}


class ActionDraftStore:
    """Redis 草稿：pending 草稿按 TTL 过期；处理后保留 7 天供核验。生成新草稿时写审计记录。"""

    def __init__(self, redis: Any, audit: Any = None):
        self._redis = redis
        self._audit = audit

    @staticmethod
    def _key(draft_id: str) -> str:
        return "action_draft:" + draft_id

    @staticmethod
    def _claim_key(draft_id: str) -> str:
        return "action_draft_claim:" + draft_id

    @staticmethod
    def _conversation_key(user_id: str, conv_id: str) -> str:
        identity = json.dumps([user_id, conv_id], ensure_ascii=True)
        return "action_drafts_conv:" + hashlib.sha256(identity.encode()).hexdigest()

    async def create(self, *, user_id: str, conv_id: str, request_id: str, agent_type: str,
                     spec: Any, args: Dict[str, Any], entities: Optional[Dict[str, Any]] = None,
                     lang: str = language.DEFAULT, actor_role: Optional[str] = None) -> Dict[str, Any]:
        """生成草稿；同一用户、会话、角色下相同工具和参数的 pending 草稿只保留一个。"""
        ttl = draft_ttl_s()
        identity = json.dumps([user_id, conv_id, agent_type, spec.name, args], sort_keys=True, ensure_ascii=True)
        dedupe_key = "action_draft_dedupe:" + hashlib.sha256(identity.encode()).hexdigest()
        now = time.time()
        draft = {
            "draft_id": "act_" + secrets.token_urlsafe(18),
            "status": "pending",
            "tool_name": spec.name,
            "agent_type": agent_type,
            "args": args,
            "risk_categories": list(spec.risk_categories),
            "summary": summarize(spec, args, lang),
            "language": lang,
            "user_id": user_id,
            "conv_id": conv_id,
            "request_id": request_id,
            "entities": entities or {},
            "fingerprint": tool_fingerprint(spec),
            "dedupe_key": dedupe_key,
            "created_at": now,
            "expires_at": now + ttl,
            "decided_at": None,
            "result": None,
            "error": None,
        }
        # 先写草稿再占去重键，避免并发读到尚未写入的草稿 ID。
        await self._save(draft, ttl)
        if not await self._redis.set(dedupe_key, draft["draft_id"], nx=True, ex=ttl):
            existing_id = await self._redis.get(dedupe_key)
            existing = await self.get(existing_id) if existing_id else None
            if existing and existing["status"] == "pending" and existing["expires_at"] > now:
                await self._redis.delete(self._key(draft["draft_id"]))
                return existing
            await self._redis.set(dedupe_key, draft["draft_id"], ex=ttl)
        # 按会话记录草稿 ID，后续轮次可以列出并撤回仍在等待确认的草稿。
        conversation = self._conversation_key(user_id, conv_id)
        await self._redis.sadd(conversation, draft["draft_id"])
        await self._redis.expire(conversation, ttl)
        if self._audit is not None:
            await self._audit.record("action.draft_created", **_audit_fields(draft, role=actor_role, args=args,
                                                                            summary=draft["summary"]))
        return draft

    async def get(self, draft_id: Any) -> Optional[Dict[str, Any]]:
        if not isinstance(draft_id, str) or not _DRAFT_ID.fullmatch(draft_id):
            return None
        raw = await self._redis.get(self._key(draft_id))
        return json.loads(raw) if raw else None

    async def pending_in_conversation(self, user_id: str, conv_id: str) -> List[Dict[str, Any]]:
        """本会话中仍在等待确认、未过期的草稿，按生成时间排序。"""
        conversation = self._conversation_key(user_id, conv_id)
        pending, stale = [], []
        for draft_id in await self._redis.smembers(conversation):
            draft = await self.get(draft_id)
            if not draft or draft["user_id"] != user_id or draft["conv_id"] != conv_id:
                stale.append(draft_id)
            elif draft["status"] == "pending" and draft["expires_at"] > time.time():
                pending.append(draft)
        if stale:
            await self._redis.srem(conversation, *stale)
        return sorted(pending, key=lambda draft: draft["created_at"])

    async def claim(self, draft_id: str, decision: str) -> bool:
        """原子占用决定权：确认与拒绝只能成功一次。"""
        return bool(await self._redis.set(self._claim_key(draft_id), decision, nx=True, ex=DECIDED_TTL_S))

    async def save_decided(self, draft: Dict[str, Any]) -> None:
        await self._save(draft, DECIDED_TTL_S)
        await self._redis.delete(draft["dedupe_key"])

    async def _save(self, draft: Dict[str, Any], ttl: int) -> None:
        await self._redis.set(self._key(draft["draft_id"]), json.dumps(draft, ensure_ascii=False), ex=ttl)


# ── 确认 / 拒绝 ───────────────────────────────────────────────────────────────

class ActionService:
    """用户对草稿的查看、拒绝和确认执行。resolve_tool(agent_type, name) 返回当前工具规格。

    传入 audit 时，确认请求、执行结果、拒绝和被拒原因都写审计记录；
    确认请求的审计写入失败时不执行动作（返回 503），保证不会有无记录的执行。
    """

    def __init__(self, store: ActionDraftStore, resolve_tool: Callable[[str, str], Any], audit: Any = None):
        self._store = store
        self._resolve_tool = resolve_tool
        self._audit = audit

    async def _record(self, event: str, *, strict: bool = False, **fields: Any) -> None:
        if self._audit is not None:
            await self._audit.record(event, strict=strict, **fields)

    async def view(self, draft_id: str, user_id: str) -> Dict[str, Any]:
        return public_view(await self._owned(draft_id, user_id))

    async def reject(self, draft_id: str, user_id: str) -> Dict[str, Any]:
        try:
            draft = await self._owned(draft_id, user_id)
            self._require_pending(draft)
            if not await self._store.claim(draft_id, "rejected"):
                raise ActionError(409, "草稿正在处理或已处理", public_view(draft))
        except ActionError as ex:
            await self._record("action.denied", decision="reject", draft_id=draft_id, user_id=user_id,
                               status_code=ex.status_code, reason=ex.message)
            raise
        draft.update(status="rejected", decided_at=time.time())
        await self._store.save_decided(draft)
        await self._record("action.rejected", **_audit_fields(draft))
        return public_view(draft)

    async def withdraw_pending(self, user_id: str, conv_id: str, *, tool_name: Optional[str] = None,
                               order_id: Optional[str] = None, exclude_request: Optional[str] = None,
                               request_id: Optional[str] = None, by_agent: Optional[str] = None) -> List[Dict[str, Any]]:
        """用户在对话中改变主意时，撤回本会话里之前生成、仍在等待确认的草稿。

        只能撤回、不能执行：效果与用户点“放弃”相同，同样用 SET NX 占用决定权，已确认或已放弃的不受影响。
        exclude_request 是本轮的请求 ID，本轮刚生成的草稿不会被撤回。
        """
        withdrawn = []
        for draft in await self._store.pending_in_conversation(user_id, conv_id):
            if exclude_request and draft["request_id"] == exclude_request:
                continue
            if tool_name and draft["tool_name"] != tool_name:
                continue
            if order_id and str((draft.get("args") or {}).get("order_id", "")).upper() != str(order_id).upper():
                continue
            if not await self._store.claim(draft["draft_id"], "rejected"):
                continue
            draft.update(status="rejected", decided_at=time.time(), withdrawn=True)
            await self._store.save_decided(draft)
            await self._record("action.withdrawn", **_audit_fields(draft, by_request=request_id, by_agent=by_agent))
            withdrawn.append(public_view(draft))
        return withdrawn

    async def confirm(self, draft_id: str, user_id: str, role: Optional[str]) -> Dict[str, Any]:
        from core.audit import AuditUnavailable

        try:
            draft = await self._owned(draft_id, user_id)
            self._require_pending(draft)
            spec = self._resolve_tool(draft["agent_type"], draft["tool_name"])
            if spec is None or tool_fingerprint(spec) != draft["fingerprint"]:
                raise ActionError(409, "工具已下线或定义已变化，请重新发起请求", public_view(draft))
            violations = check_rules(spec, draft["args"], RuleContext(user_id, role, draft["agent_type"], "execute"))
            if violations:
                raise ActionError(403, "；".join(violations), public_view(draft))
            try:
                await self._record("action.confirm_requested", strict=True, **_audit_fields(draft, role=role))
            except AuditUnavailable:
                raise ActionError(503, "审计记录暂时不可用，为保证可追溯，本次未执行，请稍后重试", public_view(draft)) from None
            if not await self._store.claim(draft_id, "confirmed"):
                raise ActionError(409, "草稿正在处理或已处理", public_view(draft))
        except ActionError as ex:
            await self._record("action.denied", decision="confirm", draft_id=draft_id, user_id=user_id, role=role,
                               status_code=ex.status_code, reason=ex.message)
            raise

        # 先落 executing：进程在执行中崩溃时，草稿停在该状态，不会被再次确认。
        draft.update(status="executing", decided_at=time.time())
        await self._store.save_decided(draft)
        req = self._execution_request(draft, user_id, role)
        try:
            result = spec.handler(req, dict(draft["args"]))
            if inspect.isawaitable(result):
                result = await asyncio.wait_for(result, EXECUTE_TIMEOUT_S)
        except asyncio.CancelledError:
            raise
        except Exception as ex:
            draft.update(status="outcome_unknown",
                         error=f"{type(ex).__name__}：执行结果未知，请先核实业务系统再决定是否重新发起")
            # 超时或连接中断时请求可能已经生效：按幂等键查一次业务系统，查到就以业务系统为准。
            await self._check_outcome(spec, draft, req)
        else:
            failed = isinstance(result, dict) and result.get("success") is False
            draft.update(status="failed" if failed else "executed", result=_bounded(result))
        await self._store.save_decided(draft)
        await self._record("action." + draft["status"], **_audit_fields(draft, role=role, result=draft.get("result"),
                                                                         error=draft.get("error")))
        return public_view(draft)

    async def verify(self, draft_id: str, user_id: str, role: Optional[str]) -> Dict[str, Any]:
        """结果未知（或执行中途进程退出）的草稿，按幂等键向业务系统核实，不会重新执行。"""
        try:
            draft = await self._owned(draft_id, user_id)
            stale = draft["status"] == "executing" and time.time() - (draft.get("decided_at") or 0) > EXECUTE_TIMEOUT_S + 30
            if draft["status"] != "outcome_unknown" and not stale:
                raise ActionError(409, f"草稿当前状态为 {draft['status']}，不需要核实", public_view(draft))
            spec = self._resolve_tool(draft["agent_type"], draft["tool_name"])
            if spec is None or getattr(spec, "verify", None) is None:
                raise ActionError(409, "该动作不支持自动核实，请到业务系统人工核验", public_view(draft))
            outcome = await self._check_outcome(spec, draft, self._execution_request(draft, user_id, role))
            if outcome == "unavailable":
                raise ActionError(503, "业务系统暂时无法核实，请稍后再试", public_view(draft))
        except ActionError as ex:
            await self._record("action.denied", decision="verify", draft_id=draft_id, user_id=user_id, role=role,
                               status_code=ex.status_code, reason=ex.message)
            raise
        if outcome == "not_found":
            draft.update(status="outcome_unknown", verified_at=time.time(),
                         error="业务系统没有查到这次操作，说明尚未生效；可以稍后再核实，或重新发起")
        await self._store.save_decided(draft)
        await self._record("action.verified", **_audit_fields(draft, role=role, outcome=outcome,
                                                              result=draft.get("result"), error=draft.get("error")))
        return {**public_view(draft), "verification": outcome}

    async def _check_outcome(self, spec: Any, draft: Dict[str, Any], req: Any) -> str:
        """按幂等键查询业务系统：found（已按结果更新草稿）、not_found、unavailable 或 unsupported。"""
        verifier = getattr(spec, "verify", None)
        if verifier is None:
            return "unsupported"
        try:
            found = await asyncio.wait_for(verifier(req, dict(draft["args"])), VERIFY_TIMEOUT_S)
        except asyncio.CancelledError:
            raise
        except Exception:
            return "unavailable"
        if not isinstance(found, dict) or not found.get("found"):
            return "not_found"
        result = found.get("result")
        failed = isinstance(result, dict) and result.get("success") is False
        draft.update(status="failed" if failed else "executed", result=_bounded(result), error=None,
                     verified_at=time.time())
        return "found"

    @staticmethod
    def _execution_request(draft: Dict[str, Any], user_id: str, role: Optional[str]) -> Any:
        """执行和核实用的请求：草稿 ID 作为业务系统幂等键。"""
        from agents.agent_orchestrator import Request
        return Request(message=draft["summary"], user_id=user_id, conv_id=draft["conv_id"],
                       entities=draft.get("entities") or {}, request_id=draft["request_id"],
                       actor_role=role, idempotency_key=draft["draft_id"],
                       language=draft.get("language") or language.DEFAULT)

    async def _owned(self, draft_id: str, user_id: str) -> Dict[str, Any]:
        draft = await self._store.get(draft_id)
        # 不区分“不存在”和“不属于你”，避免泄露他人草稿是否存在。
        if not draft or draft["user_id"] != user_id:
            raise ActionError(404, "草稿不存在、已过期或不属于当前用户")
        return draft

    @staticmethod
    def _require_pending(draft: Dict[str, Any]) -> None:
        if draft["status"] != "pending":
            raise ActionError(409, f"草稿当前状态为 {draft['status']}，不能重复处理", public_view(draft))
        if time.time() > draft["expires_at"]:
            raise ActionError(410, "草稿已过期，请重新发起请求", public_view(draft))


def _bounded(result: Any) -> Any:
    try:
        encoded = json.dumps(result, ensure_ascii=False, default=str)
    except (TypeError, ValueError):
        return {"preview": str(result)[:MAX_RESULT_CHARS], "truncated": True}
    if len(encoded) <= MAX_RESULT_CHARS:
        return json.loads(encoded)
    return {"preview": encoded[:MAX_RESULT_CHARS], "truncated": True}
