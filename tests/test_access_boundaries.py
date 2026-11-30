"""跨站访问边界：CORS 默认只允许本机来源，未启用鉴权时拒绝其他网站的写请求。"""
import json
import sys
import types

import httpx
import pytest

try:
    import chromadb  # noqa: F401
except ModuleNotFoundError:
    sys.modules["chromadb"] = types.ModuleType("chromadb")

import api.main as api

EVIL = "https://evil.example"
LOCAL = "http://localhost:5174"


@pytest.fixture
def no_auth(monkeypatch):
    monkeypatch.setenv("KORA_ENV", "development")
    monkeypatch.delenv("KORA_API_TOKENS", raising=False)
    monkeypatch.setattr(api, "_skill_manager", None)


def client():
    return httpx.AsyncClient(transport=httpx.ASGITransport(app=api.app), base_url="http://test")


def test_cors_defaults_to_local_origins_and_accepts_configured_list(monkeypatch):
    monkeypatch.delenv("KORA_CORS_ORIGINS", raising=False)
    assert api._cors_settings() == {"allow_origin_regex": api._LOCAL_ORIGIN}
    monkeypatch.setenv("KORA_CORS_ORIGINS", "https://app.example.com/, https://admin.example.com")
    assert api._cors_settings() == {"allow_origins": ["https://app.example.com", "https://admin.example.com"]}


@pytest.mark.asyncio
async def test_preflight_from_other_site_is_not_allowed(no_auth):
    headers = {"Access-Control-Request-Method": "POST", "Access-Control-Request-Headers": "content-type"}
    async with client() as http:
        evil = await http.options("/knowledge/add", headers={**headers, "Origin": EVIL})
        local = await http.options("/knowledge/add", headers={**headers, "Origin": LOCAL})
    assert "access-control-allow-origin" not in evil.headers
    assert local.headers["access-control-allow-origin"] == LOCAL


@pytest.mark.asyncio
@pytest.mark.parametrize("origin, blocked", [(EVIL, True), ("null", True), (LOCAL, False), (None, False)])
async def test_unauthenticated_simple_post_from_other_site_is_rejected(no_auth, origin, blocked):
    # 无请求体的 POST 是“简单请求”，浏览器不做预检；必须由服务端按 Origin 拒绝。
    headers = {"Origin": origin} if origin else {}
    async with client() as http:
        response = await http.post("/skills/reload", headers=headers)
    assert (response.status_code == 403) is blocked
    if not blocked:
        assert response.status_code == 503  # 到达接口本身（测试中 Skills 未初始化）


@pytest.mark.asyncio
async def test_origin_check_does_not_replace_token_auth(monkeypatch):
    token = "admin-token-with-at-least-24-chars"
    monkeypatch.setenv("KORA_API_TOKENS", json.dumps({token: {"user_id": "admin", "role": "admin"}}))
    monkeypatch.setattr(api, "_skill_manager", None)
    async with client() as http:
        anonymous = await http.post("/skills/reload", headers={"Origin": EVIL})
        admin = await http.post("/skills/reload", headers={"Origin": EVIL, "Authorization": "Bearer " + token})
    assert anonymous.status_code == 401
    # 启用鉴权后 Token 不会被浏览器自动携带，凭 Token 的请求不受来源限制。
    assert admin.status_code == 503
