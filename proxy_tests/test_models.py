"""The model list, from simulated providers."""

import asyncio

import httpx
import pytest
from aiohttp import web
from aiohttp.test_utils import TestServer

from akern import http
from akern_proxy import config, models, server

CLAUDE = """#!/bin/sh
[ "$1" = auth ] && echo '{"loggedIn": true}' && exit
echo '{"type":"control_response","response":{"request_id":"initialize","response":{"models":[{"value":"default"},{"value":"opus"}]}}}'
read -r _
"""


def test_catalog(monkeypatch, tmp_path):
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path))
    monkeypatch.setenv("PATH", f"{tmp_path}:/bin:/usr/bin")
    (tmp_path / "claude").write_text(CLAUDE)
    (tmp_path / "claude").chmod(0o755)

    async def listing(request):
        assert request.headers["Authorization"] == "Bearer key"
        rows = [
            {"id": "old", "created": 1},
            {"id": "new", "created": 2, "supported_parameters": ["tools"]},
            {"id": "no-tools", "created": 3, "supported_parameters": ["seed"]},
            {"slug": "hidden", "visibility": "hide"},
        ]
        return web.json_response({"data": rows})

    async def run():
        upstream = web.Application()
        upstream.router.add_get("/v1/models", listing)
        async with TestServer(upstream) as api, TestServer(server.app()) as proxy:
            with config.edit() as entries:
                for name, path in [("work", "/v1"), ("broken", "/nowhere")]:
                    url = str(api.make_url(path))
                    entries[name] = dict(protocol="chat", base_url=url, key_url=url, api_key="key")
            monkeypatch.setenv("AKERN_BASE_URL", str(proxy.make_url("/v1")))
            names, states = await http.models()
            assert names == ["work/new", "work/old", "claude/opus"]
            assert states["work"] == states["claude"] == models.READY
            assert states["broken"] == "model list unavailable"
            assert list(states)[-1] == "anthropic" and states["anthropic"] == models.SIGNED_OUT
            partial = []
            await models.catalog(partial)
            assert sorted(partial) == ["claude/opus", "work/new", "work/old"]
            async with httpx.AsyncClient() as client:
                url = str(proxy.make_url("/v1/models"))
                assert (await client.get(url, headers={"Origin": "http://x"})).status_code == 403

    asyncio.run(run())


def test_chatgpt_asks_for_every_release(monkeypatch, tmp_path):
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path))
    with config.edit() as entries:
        oauth = {"access_token": "a", "refresh_token": "r", "account_id": "id"}
        entries["chatgpt"] = {**config.BUILTINS["chatgpt"], "oauth": oauth}

    def send(request):
        assert request.url.params["client_version"] == models.CODEX_VERSION
        return httpx.Response(200, json={"models": [{"slug": "m", "visibility": "list"}]})

    client = httpx.AsyncClient
    monkeypatch.setattr(
        httpx, "AsyncClient", lambda **kw: client(transport=httpx.MockTransport(send), **kw)
    )
    assert asyncio.run(models.available("chatgpt")) == ["m"]


@pytest.mark.parametrize("row", [{}, {"id": ""}, {"id": "a\x1b"}, "text"])
def test_bad_rows(row):
    assert not models.usable(row)
