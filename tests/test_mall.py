"""模拟商城业务系统：服务鉴权、订单归属、幂等键与结果查询、退款与取消规则。"""
from fastapi.testclient import TestClient

from mall.app import create_app

TOKEN = "mall-test-token"


def mall(path=":memory:", users=("console_user", "demo_user")):
    return TestClient(create_app(db_path=str(path), token=TOKEN, seed_users=list(users)))


def headers(user="console_user", key=None):
    result = {"Authorization": f"Bearer {TOKEN}", "X-Kora-User": user}
    if key:
        result["Idempotency-Key"] = key
    return result


def test_requires_service_token_and_user():
    client = mall()
    assert client.get("/orders", headers={"X-Kora-User": "console_user"}).status_code == 401
    assert client.get("/orders", headers={"Authorization": "Bearer wrong", "X-Kora-User": "console_user"}).status_code == 401
    assert client.get("/orders", headers={"Authorization": f"Bearer {TOKEN}"}).status_code == 400
    unconfigured = TestClient(create_app(db_path=":memory:", token="", seed_users=[]))
    assert unconfigured.get("/orders", headers=headers()).status_code == 503
    assert client.get("/health").json() == {"status": "ok"}


def test_seeded_orders_are_only_visible_to_their_owner():
    client = mall()
    orders = {order["order_id"]: order for order in client.get("/orders", headers=headers()).json()["orders"]}
    assert set(orders) == {"A12345", "A12346", "A12347"}
    assert orders["A12345"]["status"] == "shipped" and orders["A12345"]["logistics"]["carrier"]
    assert orders["A12347"]["status"] == "paid" and orders["A12347"]["refundable_amount"] == 159
    assert orders["A12346"]["amount"] == 89
    # 他人的订单与不存在一样返回 404。
    assert client.get("/orders/B12345", headers=headers()).status_code == 404
    assert client.get("/orders/B12345", headers=headers("demo_user")).status_code == 200
    assert client.get("/refunds", params={"order_id": "B12345"}, headers=headers()).status_code == 404


def test_refund_is_idempotent_and_a_reused_key_is_rejected():
    client = mall()
    body = {"order_id": "A12347", "amount": 159, "reason": "不想要了"}
    first = client.post("/refunds", json=body, headers=headers(key="k1"))
    assert first.status_code == 201 and first.json()["status"] == "approved"
    replay = client.post("/refunds", json=body, headers=headers(key="k1"))
    assert replay.status_code == 201 and replay.json() == first.json()
    assert replay.headers["Idempotent-Replay"] == "true"
    assert client.post("/refunds", json={**body, "amount": 100}, headers=headers(key="k1")).status_code == 409
    assert client.post("/refunds", json=body, headers=headers("demo_user", key="k1")).status_code == 409

    assert len(client.get("/refunds", params={"order_id": "A12347"}, headers=headers()).json()["refunds"]) == 1
    order = client.get("/orders/A12347", headers=headers()).json()
    assert order["refunded_amount"] == 159 and order["refundable_amount"] == 0

    lookup = client.get("/requests/k1", headers=headers()).json()
    assert lookup["found"] and lookup["status_code"] == 201 and lookup["response"]["refund_id"] == first.json()["refund_id"]
    assert client.get("/requests/k1", headers=headers("demo_user")).json() == {"found": False}
    assert client.get("/requests/never-sent", headers=headers()).json() == {"found": False}


def test_rejected_writes_are_recorded_and_replayed():
    client = mall()
    over = client.post("/refunds", json={"order_id": "A12345", "amount": 300}, headers=headers(key="k2"))
    assert over.status_code == 409 and "可退金额" in over.json()["detail"]
    assert client.post("/refunds", json={"order_id": "A12345", "amount": 300}, headers=headers(key="k2")).status_code == 409
    assert client.get("/requests/k2", headers=headers()).json()["status_code"] == 409
    assert client.get("/refunds", headers=headers()).json()["refunds"] == []
    assert client.post("/refunds", json={"order_id": "A12345", "amount": 1}, headers=headers()).status_code == 400


def test_shipped_orders_need_review_and_only_unshipped_orders_can_be_cancelled():
    client = mall()
    shipped = client.post("/refunds", json={"order_id": "A12345", "amount": 99}, headers=headers(key="r1"))
    assert shipped.json()["status"] == "pending_review"
    assert client.post("/orders/A12345/cancel", json={}, headers=headers(key="c1")).status_code == 409

    cancelled = client.post("/orders/A12347/cancel", json={"reason": "买错了"}, headers=headers(key="c2"))
    assert cancelled.status_code == 200
    assert cancelled.json()["status"] == "cancelled" and cancelled.json()["refund"]["amount"] == 159
    assert client.post("/orders/A12347/cancel", json={}, headers=headers(key="c3")).status_code == 409
    assert client.post("/refunds", json={"order_id": "A12347", "amount": 1}, headers=headers(key="r2")).status_code == 409


def test_tickets_check_order_ownership():
    client = mall()
    foreign = {"subject": "快递没动", "summary": "三天没更新", "order_id": "B12345"}
    assert client.post("/tickets", json=foreign, headers=headers(key="t1")).status_code == 404
    created = client.post("/tickets", json={**foreign, "order_id": "A12345", "priority": "urgent"}, headers=headers(key="t2"))
    assert created.status_code == 201 and created.json()["status"] == "open"
    ticket_id = created.json()["ticket_id"]
    assert client.get(f"/tickets/{ticket_id}", headers=headers()).json()["priority"] == "urgent"
    assert client.get(f"/tickets/{ticket_id}", headers=headers("demo_user")).status_code == 404


def test_data_survives_restart_without_reseeding(tmp_path):
    path = tmp_path / "mall.db"
    client = mall(path, users=("console_user",))
    assert client.post("/refunds", json={"order_id": "A12347", "amount": 50}, headers=headers(key="k")).status_code == 201
    restarted = mall(path, users=("console_user",))
    orders = restarted.get("/orders", headers=headers()).json()["orders"]
    assert len(orders) == 3
    assert next(order for order in orders if order["order_id"] == "A12347")["refunded_amount"] == 50
    assert restarted.post("/refunds", json={"order_id": "A12347", "amount": 50}, headers=headers(key="k")).headers[
        "Idempotent-Replay"] == "true"
