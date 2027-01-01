"""Sign-ins over HTTP, with a simulated issuer and Claude CLI."""

import asyncio
import base64
import json

import httpx
import pytest
from aiohttp.test_utils import TestServer

from akern import http
from akern_proxy import config, models, oauth, server, signin
from akern_proxy.claude.claude import failure

CLAUDE = """#!/bin/sh
here=$(dirname "$0")
if [ "$2" = status ]; then
  [ -f "$here/in" ] && echo '{"loggedIn": true}' || echo '{"loggedIn": false}'
  exit
fi
echo "If the browser didn't open, visit:"
echo "https://claude.ai/oauth/authorize?code=true"
printf 'Paste code here if prompted > '
read -r code
[ "$code" = "good#state" ] && touch "$here/in" && exit
echo "Couldn't log in: That code wasn't accepted."
exit 1
"""

CLIENT = httpx.Client


@pytest.fixture(autouse=True)
def isolated(monkeypatch, tmp_path):
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path))
    monkeypatch.setenv("PATH", f"{tmp_path}:/bin:/usr/bin")
    (tmp_path / "claude").write_text(CLAUDE)
    (tmp_path / "claude").chmod(0o755)


def with_proxy(monkeypatch, check):
    async def run():
        async with TestServer(server.app()) as proxy:
            monkeypatch.setenv("AKERN_BASE_URL", str(proxy.make_url("/v1")))
            await check(proxy)
        assert not signin.current

    asyncio.run(run())


async def finished(info):
    async with asyncio.timeout(5):
        while (info := await http.signin("GET", info["id"]))["state"] == "waiting":
            await asyncio.sleep(0.02)
    return info


def issuer(monkeypatch, account, approved):
    """A ChatGPT that signs in an account once approved holds something."""
    claims = {"https://api.openai.com/auth": {"chatgpt_account_id": account}}
    payload = base64.urlsafe_b64encode(json.dumps(claims).encode()).decode()

    def send(request):
        if request.url.path.endswith("/usercode"):
            return httpx.Response(200, json={"user_code": "ABCD", "device_auth_id": "device"})
        if request.url.path.endswith("/deviceauth/token"):
            grant = {"authorization_code": "grant", "code_verifier": "verifier"}
            return httpx.Response(200 if approved else 403, json=grant)
        return httpx.Response(
            200,
            json={
                "access_token": "private-access",
                "refresh_token": "private-refresh",
                "id_token": f"x.{payload}.y",
            },
        )

    monkeypatch.setattr(
        oauth.httpx, "Client", lambda **kw: CLIENT(transport=httpx.MockTransport(send), **kw)
    )
    monkeypatch.setattr(oauth, "max", lambda *_: 0.01, raising=False)


def test_claude(monkeypatch):
    async def check(proxy):
        first = await http.signin("POST", connection="claude")
        assert first["paste"] and first["url"] == "https://claude.ai/oauth/authorize?code=true"
        process = signin.current["claude"].process
        with pytest.raises(ValueError, match="full code"):
            await http.signin("POST", first["id"], code="good")
        with pytest.raises(ValueError, match="full code"):
            await http.signin("POST", first["id"], code="a#b\nc")

        second = await http.signin("POST", connection="claude")  # replaces the first
        assert process.returncode is not None
        with pytest.raises(ValueError, match="replaced"):
            await http.signin("GET", first["id"])
        await http.signin("POST", second["id"], code="bad#state")
        assert (await finished(second))["message"] == "That code wasn't accepted."

        third = await http.signin("POST", connection="claude")
        await http.signin("POST", third["id"], code=" good#state ")
        assert (await finished(third))["state"] == "done"
        again = await http.signin("POST", connection="claude")
        assert again["state"] == "done" and "already" in again["message"] and not again["url"]

    with_proxy(monkeypatch, check)


def test_chatgpt_keeps_the_account(monkeypatch):
    async def check(proxy):
        approved = []
        issuer(monkeypatch, "mine", approved)
        info = await http.signin("POST", connection="chatgpt")
        assert (info["state"], info["code"], info["paste"]) == ("waiting", "ABCD", False)
        approved.append(1)
        info = await finished(info)
        assert info["state"] == "done" and "private" not in str(info)
        assert config.connection("chatgpt")["oauth"]["account_id"] == "mine"

        issuer(monkeypatch, "theirs", approved)
        info = await finished(await http.signin("POST", connection="chatgpt"))
        assert info["state"] == "failed" and "different" in info["message"]
        assert config.connection("chatgpt")["oauth"]["account_id"] == "mine"

    with_proxy(monkeypatch, check)


def test_cancel_saves_nothing(monkeypatch):
    async def check(proxy):
        approved = []
        issuer(monkeypatch, "mine", approved)
        info = await http.signin("POST", connection="chatgpt")
        await http.signin("DELETE", info["id"])
        approved.append(1)
        await asyncio.sleep(0.1)
        assert not config.read()

    with_proxy(monkeypatch, check)


def test_refused(monkeypatch):
    async def check(proxy):
        for name, why in [("openrouter", "API key"), ("nobody", "no connection")]:
            with pytest.raises(http.Denied, match=why):
                await http.signin("POST", connection=name)
        url = proxy.make_url("/v1/signins")
        async with httpx.AsyncClient() as client:
            for headers in ({"Origin": "http://x"}, {"Content-Type": "text/plain"}):
                reply = await client.post(str(url), json={"connection": "claude"}, headers=headers)
                assert reply.status_code == 403
        monkeypatch.setenv("AKERN_BASE_URL", str(proxy.make_url("/other")))
        with pytest.raises(http.NoSignin):
            await http.signin("POST", connection="claude")

    with_proxy(monkeypatch, check)


def test_expired_login_shows_as_signed_out(monkeypatch):
    with config.edit() as entries:
        old = {"access_token": "a", "refresh_token": "r", "account_id": "id", "expires_at": 1}
        entries["chatgpt"] = {**config.BUILTINS["chatgpt"], "oauth": old}
    monkeypatch.setattr(oauth.httpx, "post", lambda *a, **kw: httpx.Response(400))
    states = {c["name"]: c["status"] for c in asyncio.run(models.catalog())["connections"]}
    assert states["chatgpt"] == models.SIGNED_OUT


@pytest.mark.parametrize("why", ["Not logged in · Please run /login", "Failed to authenticate: x"])
def test_claude_without_a_login_is_not_retried(why):
    assert failure({"result": why, "api_error_status": None}).status == 401
