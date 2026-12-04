"""部署配置：没有默认密钥，生产模式拒绝弱密钥，/skills 不暴露服务器路径。"""
import json
import pathlib
import re

import pytest

from core.access import check_secrets, weak_secrets
from core.skill_loader import SkillManager

ROOT = pathlib.Path(__file__).resolve().parents[1]
STRONG = "s3cret-" + "x" * 20


@pytest.mark.parametrize("name", ["docker-compose.yml", "docker-compose.web.yml"])
def test_compose_files_have_no_default_secrets(name):
    text = (ROOT / name).read_text(encoding="utf-8")
    assert "kora123" not in text and "kora-mall-dev" not in text
    # 密钥变量只能以“未设置即报错”的方式引用，不能带 :- 默认值。
    for variable in ("REDIS_PASSWORD", "MALL_API_TOKEN"):
        assert not re.search(r"\$\{" + variable + r":-", text)
    assert "${REDIS_PASSWORD:?" in text


def test_env_example_leaves_secrets_empty():
    values = dict(line.split("=", 1) for line in (ROOT / ".env.example").read_text(encoding="utf-8").splitlines()
                  if line and not line.startswith("#") and "=" in line)
    assert values["REDIS_PASSWORD"] == "" and values["MALL_API_TOKEN"] == ""


@pytest.mark.parametrize("redis_url,mall_url,mall_token,expected", [
    ("redis://:kora123@redis:6379/0", "", "", ["REDIS_URL 中的 Redis 密码"]),
    ("redis://redis:6379/0", "", "", ["REDIS_URL 中的 Redis 密码"]),
    (f"redis://:{STRONG}@redis:6379/0", "http://mall:8100", "kora-mall-dev", ["KORA_MALL_TOKEN"]),
    (f"redis://:{STRONG}@redis:6379/0", "http://mall:8100", "short", ["KORA_MALL_TOKEN"]),
    (f"redis://:{STRONG}@redis:6379/0", "", "", []),
    (f"redis://:{STRONG}@redis:6379/0", "http://mall:8100", STRONG, []),
])
def test_weak_secrets_are_detected(monkeypatch, redis_url, mall_url, mall_token, expected):
    monkeypatch.setenv("REDIS_URL", redis_url)
    monkeypatch.setenv("KORA_MALL_URL", mall_url)
    monkeypatch.setenv("KORA_MALL_TOKEN", mall_token)
    assert weak_secrets() == expected


def test_production_refuses_weak_secrets_but_development_only_warns(monkeypatch):
    monkeypatch.setenv("REDIS_URL", "redis://:kora123@redis:6379/0")
    monkeypatch.delenv("KORA_MALL_URL", raising=False)
    monkeypatch.setenv("KORA_ENV", "development")
    assert check_secrets() == ["REDIS_URL 中的 Redis 密码"]
    monkeypatch.setenv("KORA_ENV", "production")
    with pytest.raises(ValueError, match="Redis"):
        check_secrets()
    monkeypatch.setenv("REDIS_URL", f"redis://:{STRONG}@redis:6379/0")
    assert check_secrets() == []


def test_skills_summary_does_not_expose_server_paths(tmp_path):
    root = tmp_path / "secret-server-dir" / "skills"
    (root / "refund").mkdir(parents=True)
    (root / "refund" / "SKILL.md").write_text("---\nname: refund\ndescription: 退款\n---\n退款规则", encoding="utf-8")
    (root / "broken.json").write_text("{not json", encoding="utf-8")
    manager = SkillManager(root_dir=str(root))
    manager.load()
    summary = manager.summary()
    encoded = json.dumps(summary, ensure_ascii=False)
    assert "secret-server-dir" not in encoded and str(tmp_path) not in encoded and "root_dir" not in summary
    assert [skill["path"] for skill in summary["skills"]] == ["refund/SKILL.md"]
    assert summary["errors"] and summary["errors"][0].startswith("broken.json: ")
