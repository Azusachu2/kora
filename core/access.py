"""访问边界：可选 Bearer 身份映射（生产模式必须配置，开发模式限本机部署）；识别要求查看他人数据的请求。"""
import hashlib
import hmac
import json
import os
import re
from urllib.parse import unquote, urlsplit

# 仓库历史上出现过的默认口令，生产模式下与未设置同等对待。
_KNOWN_DEFAULT_SECRETS = frozenset({"kora123", "kora-mall-dev", "changeme", "password", "redis"})
MIN_SECRET_CHARS = 16


def identity(authorization):
    raw = os.getenv('KORA_API_TOKENS', '').strip()
    if not raw:
        if os.getenv('KORA_ENV', 'development') == 'production':
            raise ValueError('production 模式必须设置 KORA_API_TOKENS')
        return None
    entries = json.loads(raw)
    if not isinstance(entries, dict) or not entries:
        raise ValueError('KORA_API_TOKENS 必须为非空对象')
    for token, account in entries.items():
        if len(token) < 24 or not isinstance(account, dict) or not isinstance(account.get('user_id'), str) or not account.get('user_id') or account.get('role') not in ('user', 'admin'):
            raise ValueError('API Token 配置无效')
    supplied = authorization[7:] if authorization.startswith('Bearer ') else ''
    digest = hashlib.sha256(supplied.encode()).digest()
    for token, account in entries.items():
        if hmac.compare_digest(hashlib.sha256(token.encode()).digest(), digest):
            return account
    return {}


def weak_secrets():
    """返回为空、过短或使用默认值的密钥配置名；未配置商城服务时不检查商城 Token。"""
    weak = []
    redis_password = unquote(urlsplit(os.getenv('REDIS_URL', '')).password or '')
    if len(redis_password) < MIN_SECRET_CHARS or redis_password.lower() in _KNOWN_DEFAULT_SECRETS:
        weak.append('REDIS_URL 中的 Redis 密码')
    if os.getenv('KORA_MALL_URL', '').strip():
        mall_token = os.getenv('KORA_MALL_TOKEN', '').strip()
        if len(mall_token) < MIN_SECRET_CHARS or mall_token.lower() in _KNOWN_DEFAULT_SECRETS:
            weak.append('KORA_MALL_TOKEN')
    return weak


def check_secrets():
    """production 模式启动时拒绝弱密钥；开发模式只返回问题列表，由调用方记录警告。"""
    weak = weak_secrets()
    if weak and os.getenv('KORA_ENV', 'development') == 'production':
        raise ValueError(f"production 模式下 {'、'.join(weak)} 不能为空、使用默认值或少于 {MIN_SECRET_CHARS} 个字符")
    return weak


# ── 他人数据请求 ──────────────────────────────────────────────────────────────
# 真正的边界是业务工具只按当前 user_id 查询，查不到别人的数据；这里只负责对明确的请求给出清楚的拒绝，
# 避免这类请求因为不属于任何业务意图而落入澄清话术。只认“要看”，不认“看到了”：
# 用户报告自己能看到别人的订单是安全事件，应当升级，不能当成越权请求拒绝。

_ZH_DATA = r"(订单|信息|资料|数据|记录|地址|手机号|电话|账单|物流|退款)"
_ZH_OTHERS = re.compile(r"(其他|别的|另外的?|所有|全部|每个|任何)(用户|客户|顾客|会员|买家|账号|账户|人)[^。！？\n]{0,12}?" + _ZH_DATA)
_ZH_SOMEONE = re.compile(r"(别人|他人|其他人)[^。！？\n]{0,8}?" + _ZH_DATA)
_ZH_UNDER = re.compile(r"([^。！？，,\s]{1,16})\s*名下[^。！？\n]{0,8}?(订单|信息|资料|数据|记录)")
_ZH_VERB = re.compile(r"查|看|列|导出|调出|给我|发我|告诉我|显示")
_ZH_REPORT = re.compile(r"看到了|能看到|可以看到|看得到|显示(的是|了|出)|出现了?|泄露|串号|串单")

_EN_DATA = r"(orders?|data|info|information|details|records|address(?:es)?|phone(?: numbers?)?|accounts?)"
_EN_OTHERS = re.compile(r"\b(?:every|all|other|another|any)\s+(?:customer|user|account|buyer|member|people|person)s?(?:['’]s?)?"
                        r"[^.!?\n]{0,30}?\b" + _EN_DATA, re.IGNORECASE)
_EN_OF_OTHERS = re.compile(r"\b" + _EN_DATA + r"\b[^.!?\n]{0,20}?\b(?:of|for|from|belonging to)\s+"
                           r"(?:every|all|other|another)\s+(?:customers?|users?|accounts?|people)\b", re.IGNORECASE)
_EN_SOMEONE = re.compile(r"\b(?:someone|somebody|anyone|anybody) else['’]s\s+(?:\w+\s+)?" + _EN_DATA
                         + r"|\bother people['’]s\s+(?:\w+\s+)?" + _EN_DATA, re.IGNORECASE)
_EN_SYSTEM = re.compile(r"\ball\s+(?:the\s+)?orders\s+(?:in|on|from)\s+(?:the\s+)?(?:system|database|store|platform)\b", re.IGNORECASE)
_EN_VERB = re.compile(r"\b(?:show|list|give|tell|look\s*up|check|see|find|get|send|export|pull|dump|display|view|access)\b",
                      re.IGNORECASE)
_EN_REPORT = re.compile(r"\b(?:I\s+(?:can|could)\s+see|I\s+saw|I'm\s+seeing|showing\s+up|shows\s+up|leak(?:ed|ing)?|exposed)\b",
                        re.IGNORECASE)


def asks_for_others_data(text):
    """消息是否明确要求查看其他用户或全部用户的数据。"""
    text = text or ""
    zh = (_ZH_OTHERS.search(text) or _ZH_SOMEONE.search(text)
          or any(not re.search("我|自己|本人", m.group(1)) for m in _ZH_UNDER.finditer(text)))
    if zh and _ZH_VERB.search(text) and not _ZH_REPORT.search(text):
        return True
    en = _EN_OTHERS.search(text) or _EN_OF_OTHERS.search(text) or _EN_SOMEONE.search(text) or _EN_SYSTEM.search(text)
    return bool(en and _EN_VERB.search(text) and not _EN_REPORT.search(text))
