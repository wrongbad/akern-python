"""Connection management, without touching a real account."""

import asyncio
import base64
import json
import sys
from concurrent.futures import ThreadPoolExecutor

import httpx
import pytest

from akern_proxy import __main__, config, oauth, stream


@pytest.fixture(autouse=True)
def isolated(monkeypatch, tmp_path):
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path))
    monkeypatch.setenv("PATH", str(tmp_path))


def cli(monkeypatch, *args):
    monkeypatch.setattr(sys, "argv", ["akern-proxy", *args])
    assert __main__.main() is None


def test_api_keys(monkeypatch, capsys):
    monkeypatch.setenv("OPENAI_API_KEY", "router-key")
    monkeypatch.setenv("OPENAI_BASE_URL", "https://wrong.invalid")
    keys = iter(["paid-key", "work-key"])
    monkeypatch.setattr("getpass.getpass", lambda _: next(keys))
    cli(monkeypatch, "login", "openai")
    answers = iter(["work", "", "https://work.invalid/v1/"])
    monkeypatch.setattr("builtins.input", lambda _: next(answers))
    cli(monkeypatch, "login")
    assert config.path().stat().st_mode & 0o777 == 0o600
    cli(monkeypatch, "status")
    assert "-key" not in capsys.readouterr().out
    sent = []

    def send(request):
        sent.append(
            (
                str(request.url),
                request.headers["authorization"],
                json.loads(request.content)["model"],
            )
        )
        return httpx.Response(200, text='data: {"type":"response.completed"}\n\n')

    client = httpx.AsyncClient
    monkeypatch.setattr(
        httpx, "AsyncClient", lambda **kw: client(transport=httpx.MockTransport(send), **kw)
    )

    async def run():
        for name in ["work", "openai"]:
            events = [e async for e in stream({"model": name + "/org/model", "input": "hi"})]
            assert events == [{"type": "response.completed"}]

    asyncio.run(run())
    assert sent == [
        ("https://work.invalid/v1/responses", "Bearer work-key", "org/model"),
        ("https://api.openai.com/v1/responses", "Bearer paid-key", "org/model"),
    ]
    with config.edit() as entries:
        entries["work"]["base_url"] = "https://elsewhere.invalid"
    with pytest.raises(ValueError, match="Endpoint changed"):
        config.connection("work")
    cli(monkeypatch, "logout", "work")
    assert "work" not in config.read() and "openai" in config.read()


def test_device_login_and_rotation(monkeypatch, capsys):
    claims = {"https://api.openai.com/auth": {"chatgpt_account_id": "account"}}
    payload = base64.urlsafe_b64encode(json.dumps(claims).encode()).decode()
    replies = iter(
        [
            (200, {"user_code": "ABCD", "device_auth_id": "device"}),
            (403, {}),
            (200, {"authorization_code": "grant", "code_verifier": "verifier"}),
            (
                200,
                {
                    "access_token": "private-access",
                    "refresh_token": "private-refresh",
                    "id_token": f"x.{payload}.y",
                },
            ),
        ]
    )

    def send(request):
        assert request.url.host == "auth.openai.com"
        status, body = next(replies)
        return httpx.Response(status, json=body)

    client = httpx.Client
    monkeypatch.setattr(
        httpx, "Client", lambda **kw: client(transport=httpx.MockTransport(send), **kw)
    )
    monkeypatch.setattr(oauth.time, "sleep", lambda _: None)
    cli(monkeypatch, "login", "chatgpt")
    cli(monkeypatch, "status")
    output = capsys.readouterr().out
    assert "ABCD" in output and "private-" not in output
    old = config.connection("chatgpt")["oauth"]
    assert old["account_id"] == "account"
    calls = []

    def refresh(url, **kwargs):
        calls.append(url)
        return httpx.Response(200, json={"refresh_token": "next", "access_token": "rotated"})

    monkeypatch.setattr(httpx, "post", refresh)
    with ThreadPoolExecutor(2) as pool:
        results = list(pool.map(lambda _: oauth.refresh("chatgpt", old), range(2)))
    assert len(calls) == 1 and all(r["access_token"] == "rotated" for r in results)
    with config.edit() as entries:
        entries["chatgpt"]["base_url"] = "https://elsewhere.invalid"
    with pytest.raises(ValueError, match="ChatGPT endpoint"):
        config.connection("chatgpt")
    cli(monkeypatch, "logout", "chatgpt")
    assert "rotated" not in config.path().read_text()


def test_failed_write_and_permissions():
    with config.edit() as entries:
        entries["local"] = {
            "protocol": "chat",
            "auth": "none",
            "base_url": "http://localhost:8000/v1",
        }
    before = config.path().read_bytes()
    with pytest.raises(TypeError), config.edit() as entries:
        entries["invalid"] = object()
    assert config.path().read_bytes() == before
    config.path().chmod(0o644)
    with pytest.raises(ValueError, match="chmod 600"):
        config.read()


def test_empty_status(monkeypatch, capsys):
    cli(monkeypatch, "status")
    output = capsys.readouterr().out
    assert "No connections saved" in output and "akern-proxy login" in output
    assert "CLI not installed" in output and "not configured" in output
    assert all(name in output for name in config.BUILTINS)
    assert not config.path().exists()


@pytest.mark.parametrize("logged_in", [True, False])
def test_claude_status(monkeypatch, capsys, logged_in):
    def check(cmd, **kwargs):
        assert cmd == ["claude", "auth", "status", "--json"]
        assert "ANTHROPIC_API_KEY" not in kwargs["env"]
        return __main__.subprocess.CompletedProcess(
            cmd,
            0 if logged_in else 1,
            stdout=json.dumps({"loggedIn": logged_in, "email": "secret@example.org"}),
        )

    monkeypatch.setenv("ANTHROPIC_API_KEY", "unrelated")
    monkeypatch.setattr(__main__.subprocess, "run", check)
    cli(monkeypatch, "status")
    output = capsys.readouterr().out
    assert "secret" not in output
    if logged_in:
        assert "signed in" in output and "AKERN_MODEL=claude/opus akern" in output
    else:
        assert "not signed in" in output and "claude/opus" not in output
