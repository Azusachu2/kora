"""容器内：真实 Redis 上的动作草稿——去重、并发确认只执行一次、拒绝后不能确认、过期时间。"""
import asyncio
import os
import uuid

from redis.asyncio import Redis

from agents.actions import DECIDED_TTL_S, ActionDraftStore, ActionError, ActionService, draft_ttl_s
from agents.tools import AgentToolSpec


async def main():
    redis = Redis.from_url(os.environ["REDIS_URL"], decode_responses=True)
    user, conv = "regression-" + uuid.uuid4().hex, uuid.uuid4().hex
    calls = []

    async def refund(req, args):
        calls.append(req.idempotency_key)
        await asyncio.sleep(0.05)
        return {"success": True}

    spec = AgentToolSpec("refund", "退款", {"type": "object"}, refund, retry_safe=False, risk_categories=("money",),
                         confirm_text={"zh": "退款 {amount:g} 元", "en": "Refund {amount:g}"})
    store = ActionDraftStore(redis)
    service = ActionService(store, lambda agent_type, name: spec if name == "refund" else None)
    created = []
    try:
        make = lambda amount: store.create(user_id=user, conv_id=conv, request_id=uuid.uuid4().hex,
                                           agent_type="billing", spec=spec, args={"amount": amount})
        first = await make(30)
        again = await make(30)
        assert again["draft_id"] == first["draft_id"], "相同 pending 草稿应复用"
        created.append(first["draft_id"])
        assert first["summary"] == "退款 30 元"
        ttl = await redis.ttl("action_draft:" + first["draft_id"])
        assert 0 < ttl <= draft_ttl_s(), ttl

        outcomes = await asyncio.gather(*(service.confirm(first["draft_id"], user, None) for _ in range(5)),
                                        return_exceptions=True)
        executed = [o for o in outcomes if isinstance(o, dict) and o["status"] == "executed"]
        conflicts = [o for o in outcomes if isinstance(o, ActionError) and o.status_code == 409]
        assert len(executed) == 1 and len(conflicts) == 4 and calls == [first["draft_id"]], (outcomes, calls)
        assert await redis.ttl("action_draft:" + first["draft_id"]) > DECIDED_TTL_S - 60

        other = await make(45)
        created.append(other["draft_id"])
        try:
            await service.confirm(other["draft_id"], "someone-else", None)
            raise AssertionError("他人不能确认")
        except ActionError as ex:
            assert ex.status_code == 404
        assert (await service.reject(other["draft_id"], user))["status"] == "rejected"
        try:
            await service.confirm(other["draft_id"], user, None)
            raise AssertionError("拒绝后不能确认")
        except ActionError as ex:
            assert ex.status_code == 409
        assert len(calls) == 1
        print("action drafts on real Redis: dedupe, single execution under 5 concurrent confirms, owner check, reject, TTL ok")
    finally:
        keys = [k for draft_id in created for k in ("action_draft:" + draft_id, "action_draft_claim:" + draft_id)]
        keys += [k async for k in redis.scan_iter("action_draft_dedupe:*")
                 if (await redis.get(k)) in created]
        if keys:
            await redis.delete(*keys)
        await redis.aclose()


asyncio.run(main())
