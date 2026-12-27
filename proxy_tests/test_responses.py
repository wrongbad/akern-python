"""Exercise both transports without an account, model, or external network."""

import asyncio
import json

import httpx
import pytest
from aiohttp import web
from aiohttp.test_utils import TestServer

import akern_proxy
from akern import http, responses
from akern.prompt import shell_tool
from akern_proxy import config, server
from akern_proxy.bridge import item_for, translate

REQUEST = {
    "model": "chat/test",
    "input": [{"role": "user", "content": "hi"}],
    "stream": True,
    "store": False,
    "instructions": "test",
    "tools": [shell_tool("bash")],
}


def test_transports(monkeypatch, tmp_path):
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path))
    seen = []

    async def chat(request):
        body = await request.json()
        seen.append(body)
        assert request.headers["Authorization"] == "Bearer upstream"
        if body["messages"][-1]["role"] == "tool":
            delta = {"content": "finished"}
            stop = "stop"
        else:
            delta = {
                "reasoning_content": "private",
                "tool_calls": [
                    {
                        "index": 0,
                        "id": "call_1",
                        "function": {"name": "shell", "arguments": '{"command": "true"}'},
                    }
                ],
            }
            stop = "tool_calls"
        data = {
            "choices": [{"delta": delta, "finish_reason": stop}],
            "usage": {
                "prompt_tokens": 20,
                "completion_tokens": 3,
                "prompt_tokens_details": {"cached_tokens": 11},
            },
        }
        return web.Response(
            text=f"data: {json.dumps(data)}\n\ndata: [DONE]\n\n", content_type="text/event-stream"
        )

    async def run():
        upstream = web.Application()
        upstream.router.add_post("/v1/chat/completions", chat)
        async with TestServer(upstream) as api, TestServer(server.app()) as proxy:
            with config.edit() as entries:
                entries["chat"] = {
                    "protocol": "chat",
                    "base_url": str(api.make_url("/v1")),
                    "key_url": str(api.make_url("/v1")),
                    "api_key": "upstream",
                }
            monkeypatch.setenv("OPENAI_BASE_URL", "https://unrelated.invalid/v1")
            monkeypatch.setenv("OPENAI_API_KEY", "wrong")
            monkeypatch.setenv("AKERN_API_KEY", "local")
            base = str(proxy.make_url("/v1"))
            for remote in False, True:
                monkeypatch.setenv("AKERN_BASE_URL", base if remote else "")
                live = []

                def say(kind, live=live, **fields):
                    live.append((kind, fields))

                output, end = await responses.respond(REQUEST, say)
                assert end["stop"] == "tool_use" and end["usage"]["input"] == 9
                assert [i["type"] for i in output] == ["reasoning", "function_call"]
                assert live == [("thinking", {})]
                result = {"type": "function_call_output", "call_id": "call_1", "output": "done"}
                again = {**REQUEST, "input": [*REQUEST["input"], *output, result]}
                items, end = await responses.respond(again, say)
                assert live[-1] == ("text_delta", {"text": "finished"})
                assert items[0]["content"][0]["text"] == "finished"
                assert seen[-1]["messages"][2]["reasoning_content"] == "private"
                assert (
                    seen[-1]["messages"][2]["tool_calls"][0]["function"]["arguments"]
                    == '{"command": "true"}'
                )
            assert seen[:2] == seen[2:]
            async with httpx.AsyncClient() as client:
                reply = await client.post(base + "/responses", json={**REQUEST, "stream": False})
                assert reply.json()["status"] == "completed"
                reply = await client.post(base + "/responses", json={**REQUEST, "store": True})
                assert reply.status_code == 400
                reply = await client.post(
                    base + "/responses", json=REQUEST, headers={"Origin": "https://example.org"}
                )
                assert reply.status_code == 403

    asyncio.run(run())


def test_anthropic_replay():
    blocks = [
        {"type": "thinking", "thinking": "private", "signature": "sig"},
        {"type": "text", "text": " \n"},
        {"type": "tool_use", "name": "shell", "id": "id", "input": {"command": "echo hi"}},
    ]
    items = [item_for(b) for b in blocks]
    result = {
        "type": "function_call_output",
        "call_id": "id",
        "output": [{"type": "input_image", "image_url": "data:image/png;base64,AAAA"}],
    }
    req = {**REQUEST, "input": [*REQUEST["input"], *items, result]}
    assert translate(req, "anthropic")["messages"][1]["content"] == blocks
    assert (
        translate(req, "anthropic")["messages"][2]["content"][0]["content"][0]["source"]["data"]
        == "AAAA"
    )
    assert "private" not in json.dumps(translate(req, "chat"))


def test_chatgpt_refresh(monkeypatch, tmp_path):
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path))
    monkeypatch.setenv("OPENAI_API_KEY", "other-account")
    monkeypatch.setenv("OPENAI_BASE_URL", "https://unrelated.invalid")
    with config.edit() as entries:
        entries["chatgpt"] = {
            **config.BUILTINS["chatgpt"],
            "oauth": {"account_id": "test", "access_token": "old", "refresh_token": "once"},
        }

    def refresh(url, json, **kwargs):
        assert url == "https://auth.openai.com/oauth/token"
        assert json["refresh_token"] == "once"
        return httpx.Response(200, json={"access_token": "new", "refresh_token": "twice"})

    monkeypatch.setattr(httpx, "post", refresh)
    sent = []

    def send(request):
        sent.append(request.headers["Authorization"])
        assert str(request.url) == config.CHATGPT + "/responses"
        body = json.loads(request.content)
        assert body["model"] == "test" and not body["store"] and body["stream"]
        if len(sent) == 1:
            return httpx.Response(401)
        return httpx.Response(
            200,
            text='data: {"type":"response.completed","response":{"status":"completed","output":[]}}\n\n',
        )

    client = httpx.AsyncClient
    monkeypatch.setattr(
        httpx, "AsyncClient", lambda **kw: client(transport=httpx.MockTransport(send), **kw)
    )

    async def run():
        return [e async for e in akern_proxy.stream({**REQUEST, "model": "chatgpt/test"})]

    assert asyncio.run(run())[0]["type"] == "response.completed"
    assert sent == ["Bearer old", "Bearer new"]
    assert config.connection("chatgpt")["oauth"]["refresh_token"] == "twice"


def test_cancel_and_incomplete(monkeypatch):
    monkeypatch.setenv("AKERN_BASE_URL", "http://unused")
    closed = asyncio.Event()

    async def hang(request):
        try:
            yield {"type": "response.output_text.delta", "delta": "half"}
            await asyncio.Future()
        finally:
            closed.set()

    monkeypatch.setattr(http, "stream", hang)

    async def run():
        task = asyncio.create_task(responses.respond(REQUEST, lambda *a, **k: None))
        await asyncio.sleep(0)
        task.cancel()
        items, end = await task
        assert items[0]["content"] == "half" and end["stop"] == "aborted"
        assert closed.is_set()

    asyncio.run(run())
    bad = {"type": "function_call", "status": "incomplete"}
    assert responses.finish({"output": [bad], "status": "incomplete"})[0] == []
    with pytest.raises(responses.ProviderError):
        responses.finish({"output": [bad], "status": "completed"})


def test_remote_session_replay(tmp_path, monkeypatch):
    from akern.agent import Session

    monkeypatch.setenv("AKERN_BASE_URL", "https://example.invalid/v1")
    monkeypatch.setenv("AKERN_API_KEY", "test-key")
    opaque = {"type": "reasoning", "id": "rs_test", "summary": [], "encrypted_content": "opaque"}
    path = tmp_path / "session"
    sent = []

    def send(request):
        assert str(request.url) == "https://example.invalid/v1/responses"
        assert request.headers["Authorization"] == "Bearer test-key"
        sent.append(json.loads(request.content))
        event = {
            "type": "response.completed",
            "response": {"status": "completed", "output": [opaque]},
        }
        return httpx.Response(
            200,
            text=f": comment\r\nevent: response.completed\r\ndata: {json.dumps(event)}\r\n\r\ndata: [DONE]\r\n\r\n",
        )

    client = httpx.AsyncClient
    monkeypatch.setattr(
        httpx, "AsyncClient", lambda **kw: client(transport=httpx.MockTransport(send), **kw)
    )

    async def run():
        from akern.agent import run

        for prompt in ("first", "second"):
            with path.open("ab", buffering=0) as log:
                session = Session(log)
                session.say("send", content=prompt)
                session.say("eof")
                async with asyncio.TaskGroup() as workers:
                    async for event in run(session, workers):
                        assert event["type"] != "error"
        with (tmp_path / "other").open("ab") as log:
            assert Session(log).cache_key != sent[0]["prompt_cache_key"]

    asyncio.run(run())
    assert sent[0]["prompt_cache_key"] == sent[1]["prompt_cache_key"]
    assert sent[1]["input"][1] == opaque
    assert not sent[1]["store"] and "previous_response_id" not in sent[1]
    assert all("messages" not in req and "session" not in req for req in sent)
