"""模拟商城业务系统：订单、退款、取消订单、人工工单。

给 Kora 的业务工具提供一个真实的 HTTP 后端，用来跑通“草稿 → 用户确认 → 执行 → 审计 → 结果核实”整条链路。
它是独立服务（docker compose 中的 mall），不读 Kora 的任何数据。

- 服务间鉴权：Authorization: Bearer <MALL_API_TOKEN>；用户身份由 X-Kora-User 传入，
  只有持服务 Token 的调用方能代表用户。
- 订单归属：订单不属于该用户时与不存在一样返回 404，不泄露他人订单是否存在。
- 幂等：所有写操作必须带 Idempotency-Key。同一 key 重放返回首次结果（含失败结果）；
  key 相同但请求内容不同返回 409。
- 结果查询：GET /requests/{key} 返回该 key 的处理结果，调用方在超时等情况下据此核实是否已执行。

数据存 SQLite（MALL_DB_PATH），首次启动为 MALL_SEED_USERS 中的每个用户生成三笔演示订单：
已发货、已签收、待发货。启动方式：uvicorn mall.app:create_app --factory
"""
import hashlib
import hmac
import json
import os
import secrets
import sqlite3
import threading
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

from fastapi import Depends, FastAPI, Header, HTTPException
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

# 订单状态：pending_payment 待支付 / paid 待发货 / shipped 已发货 / delivered 已签收 / cancelled 已取消
REFUNDABLE = {"paid", "shipped", "delivered"}
CANCELLABLE = {"pending_payment", "paid"}
REFUND_WINDOW_DAYS = 30

SCHEMA = """
CREATE TABLE IF NOT EXISTS orders (
    order_id TEXT PRIMARY KEY, user_id TEXT NOT NULL, status TEXT NOT NULL, items TEXT NOT NULL,
    amount REAL NOT NULL, paid_amount REAL NOT NULL, refunded_amount REAL NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL, shipped_at TEXT, delivered_at TEXT,
    carrier TEXT, tracking_no TEXT, logistics_status TEXT, logistics_updated_at TEXT);
CREATE TABLE IF NOT EXISTS refunds (
    refund_id TEXT PRIMARY KEY, order_id TEXT NOT NULL, user_id TEXT NOT NULL, amount REAL NOT NULL,
    reason TEXT, status TEXT NOT NULL, created_at TEXT NOT NULL, idempotency_key TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS tickets (
    ticket_id TEXT PRIMARY KEY, user_id TEXT NOT NULL, subject TEXT NOT NULL, summary TEXT NOT NULL,
    priority TEXT NOT NULL, order_id TEXT, status TEXT NOT NULL, created_at TEXT NOT NULL, idempotency_key TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS requests (
    key TEXT PRIMARY KEY, user_id TEXT NOT NULL, endpoint TEXT NOT NULL, request_hash TEXT NOT NULL,
    status_code INTEGER NOT NULL, response TEXT NOT NULL, created_at TEXT NOT NULL);
"""


def _now() -> datetime:
    return datetime.now(timezone.utc)


def _iso(value: datetime) -> str:
    return value.isoformat(timespec="seconds")


class RefundIn(BaseModel):
    order_id: str = Field(min_length=1, max_length=40)
    amount: float = Field(gt=0)
    reason: str = Field(default="", max_length=300)


class CancelIn(BaseModel):
    reason: str = Field(default="", max_length=300)


class TicketIn(BaseModel):
    subject: str = Field(min_length=1, max_length=120)
    summary: str = Field(min_length=1, max_length=2000)
    priority: str = Field(default="normal", pattern="^(normal|urgent)$")
    order_id: Optional[str] = Field(default=None, max_length=40)


class Store:
    """SQLite 存储；单连接加锁，写操作在事务内完成。"""

    def __init__(self, path: str):
        if path != ":memory:":
            Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.lock = threading.RLock()       # 单连接：读写都串行，写事务内的读复用同一把锁
        self.conn = sqlite3.connect(path, check_same_thread=False, isolation_level=None)
        self.conn.row_factory = sqlite3.Row
        self.conn.executescript(SCHEMA)

    def seed(self, users: List[str]) -> None:
        templates = [
            ("shipped", [{"name": "运动鞋", "quantity": 1, "price": 299.0}], 6, 4, None, "运输中"),
            ("delivered", [{"name": "纯棉T恤", "quantity": 2, "price": 44.5}], 9, 7, 3, "已签收"),
            ("paid", [{"name": "蓝牙耳机", "quantity": 1, "price": 159.0}], 1, None, None, None),
        ]
        now = _now()
        with self.lock:
            for index, user in enumerate(users):
                letter = "ABCDEFGHJKMNPQRSTUVWXYZ"[index % 23]
                for offset, (status, items, created, shipped, delivered, logistics) in enumerate(templates):
                    order_id = f"{letter}{12345 + offset}"
                    if self.conn.execute("SELECT 1 FROM orders WHERE order_id=?", (order_id,)).fetchone():
                        continue
                    amount = round(sum(item["price"] * item["quantity"] for item in items), 2)
                    self.conn.execute(
                        "INSERT INTO orders VALUES (?,?,?,?,?,?,0,?,?,?,?,?,?,?)",
                        (order_id, user, status, json.dumps(items, ensure_ascii=False), amount, amount,
                         _iso(now - timedelta(days=created)),
                         _iso(now - timedelta(days=shipped)) if shipped is not None else None,
                         _iso(now - timedelta(days=delivered)) if delivered is not None else None,
                         "顺丰速运" if shipped is not None else None,
                         f"SF{1000000000 + index * 10 + offset}" if shipped is not None else None,
                         logistics, _iso(now - timedelta(days=2)) if logistics else None))

    # ── 读 ──
    def order(self, user: str, order_id: str) -> Dict[str, Any]:
        with self.lock:
            row = self.conn.execute("SELECT * FROM orders WHERE order_id=? AND user_id=?", (order_id, user)).fetchone()
        if row is None:
            raise HTTPException(404, "订单不存在或不属于当前用户")
        return self._order_view(row)

    def orders(self, user: str, limit: int) -> List[Dict[str, Any]]:
        with self.lock:
            rows = self.conn.execute("SELECT * FROM orders WHERE user_id=? ORDER BY created_at DESC LIMIT ?",
                                     (user, limit)).fetchall()
        return [self._order_view(row) for row in rows]

    def refunds(self, user: str, order_id: Optional[str]) -> List[Dict[str, Any]]:
        with self.lock:
            if order_id:
                self.order(user, order_id)
                rows = self.conn.execute("SELECT * FROM refunds WHERE user_id=? AND order_id=? ORDER BY created_at DESC",
                                         (user, order_id)).fetchall()
            else:
                rows = self.conn.execute("SELECT * FROM refunds WHERE user_id=? ORDER BY created_at DESC LIMIT 20",
                                         (user,)).fetchall()
        return [self._refund_view(row) for row in rows]

    def one(self, table: str, column: str, user: str, value: str) -> Dict[str, Any]:
        with self.lock:
            row = self.conn.execute(f"SELECT * FROM {table} WHERE {column}=? AND user_id=?", (value, user)).fetchone()
        if row is None:
            raise HTTPException(404, "记录不存在或不属于当前用户")
        return self._refund_view(row) if table == "refunds" else self._ticket_view(row)

    @staticmethod
    def _order_view(row: sqlite3.Row) -> Dict[str, Any]:
        refundable = 0.0
        if row["status"] in REFUNDABLE:
            refundable = round(row["paid_amount"] - row["refunded_amount"], 2)
            if row["delivered_at"] and _now() - datetime.fromisoformat(row["delivered_at"]) > timedelta(days=REFUND_WINDOW_DAYS):
                refundable = 0.0
        return {"order_id": row["order_id"], "status": row["status"], "items": json.loads(row["items"]),
                "amount": row["amount"], "paid_amount": row["paid_amount"], "refunded_amount": row["refunded_amount"],
                "refundable_amount": refundable, "created_at": row["created_at"], "shipped_at": row["shipped_at"],
                "delivered_at": row["delivered_at"],
                "logistics": ({"carrier": row["carrier"], "tracking_no": row["tracking_no"],
                               "status": row["logistics_status"], "updated_at": row["logistics_updated_at"]}
                              if row["carrier"] else None)}

    @staticmethod
    def _refund_view(row: sqlite3.Row) -> Dict[str, Any]:
        return {key: row[key] for key in ("refund_id", "order_id", "amount", "reason", "status", "created_at")}

    @staticmethod
    def _ticket_view(row: sqlite3.Row) -> Dict[str, Any]:
        return {key: row[key] for key in ("ticket_id", "subject", "priority", "order_id", "status", "created_at")}

    # ── 写（在 idempotent 的事务内调用）──
    def refund(self, user: str, body: RefundIn, key: str) -> Tuple[int, Dict[str, Any]]:
        order = self.order(user, body.order_id)
        if order["status"] not in REFUNDABLE:
            raise HTTPException(409, f"订单当前状态为 {order['status']}，不能申请退款")
        amount = round(body.amount, 2)
        if amount > order["refundable_amount"]:
            raise HTTPException(409, f"退款金额超过可退金额 {order['refundable_amount']:g} 元")
        # 未发货直接退款；已发货或已签收需审核（通常要先退货）。未发货订单全额退款后关闭。
        status = "approved" if order["status"] == "paid" else "pending_review"
        if order["status"] == "paid" and abs(amount - order["refundable_amount"]) < 0.005:
            self.conn.execute("UPDATE orders SET status='cancelled' WHERE order_id=?", (body.order_id,))
        refund_id = "R" + secrets.token_hex(5).upper()
        created = _iso(_now())
        self.conn.execute("INSERT INTO refunds VALUES (?,?,?,?,?,?,?,?)",
                          (refund_id, body.order_id, user, amount, body.reason, status, created, key))
        self.conn.execute("UPDATE orders SET refunded_amount = refunded_amount + ? WHERE order_id=?", (amount, body.order_id))
        return 201, {"refund_id": refund_id, "order_id": body.order_id, "amount": amount, "status": status,
                     "created_at": created}

    def cancel(self, user: str, order_id: str, body: CancelIn, key: str) -> Tuple[int, Dict[str, Any]]:
        order = self.order(user, order_id)
        if order["status"] not in CANCELLABLE:
            raise HTTPException(409, f"订单当前状态为 {order['status']}，不能取消；已发货的订单请申请退货退款")
        refund = None
        if order["status"] == "paid" and order["refundable_amount"] > 0:
            refund_id = "R" + secrets.token_hex(5).upper()
            created = _iso(_now())
            self.conn.execute("INSERT INTO refunds VALUES (?,?,?,?,?,?,?,?)",
                              (refund_id, order_id, user, order["refundable_amount"], body.reason or "取消订单",
                               "approved", created, key))
            self.conn.execute("UPDATE orders SET refunded_amount = paid_amount WHERE order_id=?", (order_id,))
            refund = {"refund_id": refund_id, "amount": order["refundable_amount"], "status": "approved"}
        self.conn.execute("UPDATE orders SET status='cancelled' WHERE order_id=?", (order_id,))
        return 200, {"order_id": order_id, "status": "cancelled", "refund": refund}

    def ticket(self, user: str, body: TicketIn, key: str) -> Tuple[int, Dict[str, Any]]:
        if body.order_id:
            self.order(user, body.order_id)
        ticket_id = "T" + secrets.token_hex(5).upper()
        created = _iso(_now())
        self.conn.execute("INSERT INTO tickets VALUES (?,?,?,?,?,?,?,?,?)",
                          (ticket_id, user, body.subject, body.summary, body.priority, body.order_id, "open", created, key))
        return 201, {"ticket_id": ticket_id, "subject": body.subject, "priority": body.priority,
                     "order_id": body.order_id, "status": "open", "created_at": created}

    def idempotent(self, user: str, endpoint: str, key: Optional[str], payload: Any,
                   action: Callable[[], Tuple[int, Dict[str, Any]]]) -> JSONResponse:
        if not key or len(key) > 128:
            raise HTTPException(400, "写操作必须带 Idempotency-Key（不超过 128 字符）")
        digest = hashlib.sha256(json.dumps([endpoint, payload], sort_keys=True, ensure_ascii=True).encode()).hexdigest()
        with self.lock:
            row = self.conn.execute("SELECT * FROM requests WHERE key=?", (key,)).fetchone()
            if row is not None:
                if row["user_id"] != user or row["request_hash"] != digest:
                    raise HTTPException(409, "Idempotency-Key 已用于另一个请求")
                return JSONResponse(json.loads(row["response"]), status_code=row["status_code"],
                                    headers={"Idempotent-Replay": "true"})
            self.conn.execute("BEGIN IMMEDIATE")
            try:
                try:
                    status, response = action()
                except HTTPException as ex:
                    status, response = ex.status_code, {"detail": ex.detail}
                self.conn.execute("INSERT INTO requests VALUES (?,?,?,?,?,?,?)",
                                  (key, user, endpoint, digest, status, json.dumps(response, ensure_ascii=False), _iso(_now())))
                self.conn.execute("COMMIT")
            except BaseException:
                self.conn.execute("ROLLBACK")
                raise
        return JSONResponse(response, status_code=status)

    def request_result(self, user: str, key: str) -> Dict[str, Any]:
        with self.lock:
            row = self.conn.execute("SELECT * FROM requests WHERE key=? AND user_id=?", (key, user)).fetchone()
        if row is None:
            return {"found": False}
        return {"found": True, "endpoint": row["endpoint"], "status_code": row["status_code"],
                "response": json.loads(row["response"]), "created_at": row["created_at"]}


def create_app(db_path: Optional[str] = None, token: Optional[str] = None,
               seed_users: Optional[List[str]] = None) -> FastAPI:
    db_path = db_path or os.getenv("MALL_DB_PATH", "/app/data/mall/mall.db")
    token = token if token is not None else os.getenv("MALL_API_TOKEN", "")
    if seed_users is None:
        seed_users = [u.strip() for u in os.getenv("MALL_SEED_USERS", "console_user,demo_user,u1").split(",") if u.strip()]
    store = Store(db_path)
    store.seed(seed_users)
    app = FastAPI(title="Kora 模拟商城业务系统", version="1.0.0")

    def caller(authorization: str = Header(default=""), x_kora_user: str = Header(default="")) -> str:
        if not token:
            raise HTTPException(503, "未配置 MALL_API_TOKEN")
        if not hmac.compare_digest(authorization.encode(), f"Bearer {token}".encode()):
            raise HTTPException(401, "服务凭证无效")
        if not x_kora_user or len(x_kora_user) > 128:
            raise HTTPException(400, "缺少 X-Kora-User")
        return x_kora_user

    @app.get("/health")
    def health():
        return {"status": "ok"}

    @app.get("/orders")
    def list_orders(limit: int = 10, user: str = Depends(caller)):
        return {"orders": store.orders(user, max(1, min(limit, 50)))}

    @app.get("/orders/{order_id}")
    def get_order(order_id: str, user: str = Depends(caller)):
        return store.order(user, order_id)

    @app.post("/orders/{order_id}/cancel")
    def cancel_order(order_id: str, body: CancelIn, user: str = Depends(caller),
                     idempotency_key: Optional[str] = Header(default=None)):
        return store.idempotent(user, f"cancel:{order_id}", idempotency_key, body.model_dump(),
                                lambda: store.cancel(user, order_id, body, idempotency_key))

    @app.get("/refunds")
    def list_refunds(order_id: Optional[str] = None, user: str = Depends(caller)):
        return {"refunds": store.refunds(user, order_id)}

    @app.post("/refunds")
    def create_refund(body: RefundIn, user: str = Depends(caller), idempotency_key: Optional[str] = Header(default=None)):
        return store.idempotent(user, "refund", idempotency_key, body.model_dump(),
                                lambda: store.refund(user, body, idempotency_key))

    @app.get("/refunds/{refund_id}")
    def get_refund(refund_id: str, user: str = Depends(caller)):
        return store.one("refunds", "refund_id", user, refund_id)

    @app.post("/tickets")
    def create_ticket(body: TicketIn, user: str = Depends(caller), idempotency_key: Optional[str] = Header(default=None)):
        return store.idempotent(user, "ticket", idempotency_key, body.model_dump(),
                                lambda: store.ticket(user, body, idempotency_key))

    @app.get("/tickets/{ticket_id}")
    def get_ticket(ticket_id: str, user: str = Depends(caller)):
        return store.one("tickets", "ticket_id", user, ticket_id)

    @app.get("/requests/{key}")
    def request_result(key: str, user: str = Depends(caller)):
        return store.request_result(user, key)

    app.state.store = store
    return app
