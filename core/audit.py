"""只追加的审计记录：写入 Redis Stream（audit:events），同时输出一行结构化日志（logger kora.audit）。

记录高风险动作的生成、确认、拒绝、执行结果、被拒原因，以及管理员的写操作。
Stream 不设过期时间，只按 KORA_AUDIT_MAX_EVENTS（默认 100000 条）近似截断最旧的记录；
需要更长期保存时，采集 kora.audit 日志到外部存储。参数中的密码、密钥等字段写入前先脱敏。
"""
import json
import logging
import os
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from core.redaction import redact

AUDIT_STREAM = "audit:events"
logger = logging.getLogger("kora.audit")


class AuditUnavailable(RuntimeError):
    """严格模式下审计记录写入失败；调用方应拒绝继续执行高风险动作。"""


def max_events() -> int:
    try:
        return max(1000, int(os.getenv("KORA_AUDIT_MAX_EVENTS", "100000")))
    except ValueError:
        return 100000


class AuditLog:
    def __init__(self, redis: Any):
        self._redis = redis

    async def record(self, event: str, *, strict: bool = False, **fields: Any) -> Dict[str, Any]:
        """写入一条审计事件。strict=True 时写入失败抛 AuditUnavailable，否则只记错误日志。"""
        entry = {"ts": datetime.now(timezone.utc).isoformat(timespec="milliseconds"), "event": event,
                 **redact({key: value for key, value in fields.items() if value is not None})}
        encoded = json.dumps(entry, ensure_ascii=False, default=str)
        logger.info(encoded)
        try:
            await self._redis.xadd(AUDIT_STREAM, {"data": encoded}, maxlen=max_events(), approximate=True)
        except Exception as ex:
            logger.error("审计记录写入失败: %s %s", event, type(ex).__name__)
            if strict:
                raise AuditUnavailable(event) from ex
        return entry

    async def recent(self, limit: int = 50, event: Optional[str] = None) -> List[Dict[str, Any]]:
        """最近的审计事件，新的在前；event 可按前缀过滤，例如 action. 或 admin.。"""
        limit = max(1, min(int(limit or 50), 500))
        rows = await self._redis.xrevrange(AUDIT_STREAM, count=limit if not event else min(limit * 20, 5000))
        items = []
        for entry_id, values in rows:
            try:
                item = json.loads(values.get("data", "{}"))
            except (TypeError, ValueError):
                continue
            if event and not str(item.get("event", "")).startswith(event):
                continue
            items.append({"id": entry_id, **item})
            if len(items) >= limit:
                break
        return items
