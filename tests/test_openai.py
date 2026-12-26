"""The openai provider, against a mock Chat Completions server on 127.0.0.1.
The first path segment picks the scenario: OPENAI_BASE_URL=http://127.0.0.1:PORT/text."""

import asyncio
import json
import re
import shlex
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from akern import providers
from akern.events import (
    ChatMessage, Request, Result, Text, TextDelta, ToolResult, ToolUse, TurnEnd, Usage, assistant, user,
)
from akern.model import relay
from akern.providers.openai import rejects
from akern.tools import TOOLS


def chunk(delta=None, finish=None):
    return {"choices": [{"index": 0, "delta": delta or {}, "finish_reason": finish}]}


def call(index=None, id=None, name=None, args=None):
    tc = {k: v for k, v in [("index", index), ("id", id)] if v is not None}
    tc["function"] = {k: v for k, v in [("name", name), ("arguments", args)] if v is not None}
    return chunk({"tool_calls": [tc]})


USAGE = {"choices": [], "usage": {"prompt_tokens": 10, "completion_tokens": 2, "prompt_tokens_details": {"cached_tokens": 4}}}
TEXT = [chunk({"role": "assistant", "content": ""}), chunk({"content": "Hel"}), chunk({"content": "lo"}),
        chunk(finish="stop"), USAGE]
STREAMS = {
    "tools": [chunk({"role": "assistant", "content": "Let me look."}), call(0, "call_1", "shell", ""),
              call(0, args='{"comm'), call(1, "call_2", "shell", '{"command":'), call(0, args='and":"ls"}'),
              call(1, args='"date","wait":0}'), chunk(finish="tool_calls")],
    "noindex": [call(id="a", name="shell", args=""), call(args='{"command":'), call(args='"pwd"}'),
                call(id="b", name="shell", args='{"command":"date"}'), chunk(finish="tool_calls")],
    "stopcalls": [call(0, "call_9", "shell", '{"command":"true"}'), chunk(finish="stop")],
}


IMAGE = {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "iVBORw0KGgo="}}
ADD = f"import json,sys; print(json.dumps(dict(role='user', content=[{IMAGE}])), file=open(sys.argv[1], 'a'))"


class Mock(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    requests: dict[str, tuple[dict, str]] = {}  # scenario: (body, Authorization)

    def log_message(self, *args):
        pass

    def do_POST(self):
        scenario = self.path.strip("/").split("/")[0]
        body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))))
        Mock.requests[scenario] = (body, self.headers.get("Authorization", ""))
        stream = STREAMS.get(scenario, TEXT)
        if scenario == "unauthorized":
            return self.plain(401, {"error": {"message": "Incorrect API key provided: sk-test", "code": "invalid_api_key"}})
        if scenario == "strerror":
            return self.plain(404, {"error": "model not found"})
        if scenario == "blind" and any(isinstance(m["content"], list) for m in body["messages"]):
            return self.plain(400, {"error": {"message": "this model cannot see"}})
        if scenario.startswith("flood"):
            if any(len(m["content"] or "") > 200_000 for m in body["messages"]):
                kind = scenario.removeprefix("flood")
                if kind == "stream":
                    stream = [{"error": {"message": "too many tokens", "code": "context_length_exceeded"}}]
                else:
                    return self.plain(int(kind), {"error": {"message": "Request too large for m on tokens per min"}})
            elif len(body["messages"]) == 2:
                stream = [call(0, "c1", "shell", '{"command":"seq 100000"}'), chunk(finish="tool_calls")]
        if scenario == "picky":
            if "BAD" in [m["content"] for m in body["messages"]]:
                return self.plain(400, {"error": {"message": "BAD is not allowed"}})
            if any(len(m["content"]) > 20_000 for m in body["messages"]):
                return self.plain(400, {"error": {"message": "too long"}})
        if scenario in ("cat", "add") and len(body["messages"]) == 2:  # the first turn: asks for an image
            [path] = re.findall(r"Your context is (\S+),", body["messages"][0]["content"])
            command = "cat shot.png" if scenario == "cat" else shlex.join([sys.executable, "-c", ADD, path])
            stream = [call(0, "c1", "shell", json.dumps({"command": command})), chunk(finish="tool_calls")]
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Connection", "close")
        self.end_headers()
        nl = "\r\n" if scenario == "crlf" else "\n"
        prefix = "data:" if scenario == "nospace" else "data: "
        try:
            if scenario == "slow":  # some text, then nothing for a long while
                self.send(prefix + json.dumps(chunk({"content": "partial "})) + nl + nl)
                self.send(prefix + json.dumps(chunk({"content": "text"})) + nl + nl)
                time.sleep(20)
                return
            self.send(": keep-alive" + nl + nl)
            for c in stream:
                self.send(prefix + json.dumps(c) + nl + nl)
            self.send(prefix + "[DONE]" + nl + nl)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def send(self, text):
        self.wfile.write(text.encode())
        self.wfile.flush()

    def plain(self, status, obj):
        data = json.dumps(obj).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


@pytest.fixture(scope="module")
def server():
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), Mock)
    httpd.daemon_threads = True
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{httpd.server_address[1]}"
    httpd.shutdown()


@pytest.fixture
def openai(server, monkeypatch):
    """Runs one turn of the provider against a scenario; returns its events."""
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")

    def turn(scenario: str, request: Request = None):
        monkeypatch.setenv("OPENAI_BASE_URL", f"{server}/{scenario}")

        async def go():
            return [e async for e in providers.stream("openai", request or REQUEST)]
        return asyncio.run(go())
    return turn


REQUEST = Request(model="test-model", session="s", system="be brief", messages=[user(Text(text="hi"))], tools=[])


@pytest.mark.parametrize("scenario", ["text", "nospace", "crlf"])
def test_text(openai, scenario):
    *deltas, result = openai(scenario)
    assert deltas == [TextDelta(text="Hel"), TextDelta(text="lo")]
    assert result == Result(stop="end_turn", message=assistant(Text(text="Hello")),
                            usage=Usage(input=6, output=2, cache_read=4))
    body, auth = Mock.requests[scenario]
    assert body["model"] == "test-model" and body["stream"] is True
    assert body["messages"] == [{"role": "system", "content": "be brief"}, {"role": "user", "content": "hi"}]
    assert auth == "Bearer sk-test"


def test_tools(openai):
    *_, result = openai("tools")
    assert result.stop == "tool_use"
    assert result.message.content == [Text(text="Let me look."),
                                      ToolUse(id="call_1", name="shell", input={"command": "ls"}),
                                      ToolUse(id="call_2", name="shell", input={"command": "date", "wait": 0})]


def test_noindex(openai):
    [result] = openai("noindex")
    assert result.message.content == [ToolUse(id="a", name="shell", input={"command": "pwd"}),
                                      ToolUse(id="b", name="shell", input={"command": "date"})]


def test_stop_with_calls(openai):
    [result] = openai("stopcalls")
    assert result.stop == "tool_use" and len(result.message.content) == 1


def test_401(openai):
    with pytest.raises(providers.ProviderError, match="^openai: Incorrect API key"):
        openai("unauthorized")


def test_string_error(openai):
    with pytest.raises(providers.ProviderError, match="^openai: model not found$"):
        openai("strerror")


def test_request(openai):
    request = REQUEST.model_copy(update={"tools": TOOLS, "messages": [
        *REQUEST.messages,
        assistant(Text(text="ok"), ToolUse(id="t1", name="shell", input={"command": "ls"})),
        user(ToolResult(tool_use_id="t1", content=[Text(text="[exit 0]\nfile")]), Text(text="thanks"))]})
    openai("request", request)
    body, _ = Mock.requests["request"]
    assert body["messages"][1:] == [
        {"role": "user", "content": "hi"},
        {"role": "assistant", "content": "ok", "tool_calls": [
            {"id": "t1", "type": "function", "function": {"name": "shell", "arguments": '{"command":"ls"}'}}]},
        {"role": "tool", "tool_call_id": "t1", "content": "[exit 0]\nfile"},
        {"role": "user", "content": "thanks"}]
    [tool] = body["tools"]
    assert tool["type"] == "function" and tool["function"]["name"] == "shell"
    assert tool["function"]["parameters"]["required"] == ["command"]


def test_images(openai):
    """In order, as parts; and an image as this API has it, as it is."""
    linked = {"type": "image", "source": {"type": "url", "url": "http://x/y.png"}}
    native = {"type": "image_url", "image_url": {"url": "http://x/z.png"}}
    message = ChatMessage.model_validate({"role": "user", "content": [
        {"type": "tool_result", "tool_use_id": "t1", "content": "[exit 0]"},
        {"type": "text", "text": "look:"}, IMAGE, linked, native]})
    openai("images", REQUEST.model_copy(update={"messages": [message]}))
    assert Mock.requests["images"][0]["messages"][1:] == [
        {"role": "tool", "tool_call_id": "t1", "content": "[exit 0]"},
        {"role": "user", "content": [
            {"type": "text", "text": "look:"},
            {"type": "image_url", "image_url": {"url": "data:image/png;base64,iVBORw0KGgo="}},
            {"type": "image_url", "image_url": {"url": "http://x/y.png"}}, native]}]


@pytest.mark.parametrize("how", ["cat", "add"])
def test_kernel_look(server, akern, tmp_path, how):
    """The model prints an image, or adds one to its context, and is sent it next turn."""
    (tmp_path / "shot.png").write_bytes(b"\x89PNG\r\n\x1a\n")
    bot = akern(AKERN_PROVIDER="openai", AKERN_MODEL="m", OPENAI_API_KEY="k", OPENAI_BASE_URL=f"{server}/{how}")
    bot.type("what is in it?")
    bot.wait_for(lambda e: e["type"] == "run_end")
    bot.finish()
    assert not bot.of("error")
    system, asked, *rest = Mock.requests[how][0]["messages"]
    use, result, image = rest if how == "cat" else [*rest[1:], rest[0]]
    assert result["content"].startswith("[exit 0]\n" + ("[image/png, 8 bytes]" if how == "cat" else ""))
    assert asked["content"] == "what is in it?" and use["tool_calls"][0]["id"] == result["tool_call_id"] == "c1"
    assert image == {"role": "user", "content": [
        {"type": "image_url", "image_url": {"url": "data:image/png;base64,iVBORw0KGgo="}}]}


@pytest.mark.parametrize("how", ["400", "429", "stream"])
def test_kernel_flood(server, akern, tmp_path, how):
    """More output than the model takes, however the server says so: it is cut, the
    model hears why, and where all of it is; the session goes on."""
    bot = akern(AKERN_PROVIDER="openai", AKERN_MODEL="m", OPENAI_API_KEY="k", OPENAI_BASE_URL=f"{server}/flood{how}")
    bot.type("count")
    bot.wait_for(lambda e: e["type"] == "run_end")
    bot.type("and now?")
    bot.wait_for(lambda e: e["type"] == "run_end" and e["run"] == 2)
    bot.finish()
    assert [r["reason"] for r in bot.of("run_end")] == ["done", "done"] and len(bot.of("reverted")) == 1
    *_, use, result, told, answer, asked = Mock.requests[f"flood{how}"][0]["messages"]
    output = tmp_path / "s.d/calls/c1.out"
    assert result["content"].startswith("[exit 0]\n1\n2\n") and str(output) in result["content"]
    assert len(result["content"]) < 2000 and output.read_text().endswith("100000\n")
    assert told["content"].startswith("[your context was rejected: openai: ") and asked["content"] == "and now?"


@pytest.mark.parametrize("code, why, rejected", [
    (400, "", True), (429, "Rate limit reached", False), (429, "Request too large for m", True),
    (401, "", False), (500, "", False), (None, "", False), ("context_length_exceeded", "", True)])
def test_rejects(code, why, rejected):
    assert rejects(code, why) is rejected


def test_kernel_bad_image(server, akern):
    """One that is sent and rejected does not stay to fail every turn after it."""
    bot = akern(AKERN_PROVIDER="openai", AKERN_MODEL="m", OPENAI_API_KEY="k", OPENAI_BASE_URL=f"{server}/blind")
    bot.type(json.dumps({"type": "send", "content": [{"type": "text", "text": "see?"}, IMAGE]}))
    bot.wait_for(lambda e: e["type"] == "run_end")
    bot.type('{"type":"send","content":[{"type":"image"}]}')  # not an image: not sent
    bot.finish()
    assert [r["reason"] for r in bot.of("run_end")] == ["done"] and len(bot.of("reverted")) == 1
    assert [e["where"] for e in bot.of("error")] == ["provider", "send"]
    _, asked, told = Mock.requests["blind"][0]["messages"]
    assert asked["content"].startswith("see?\n[an image, left out: it is in ")
    assert "cannot see" in told["content"]


def test_stopped(server, monkeypatch):
    """A turn stopped mid-stream ends aborted, with the text it had so far."""
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    monkeypatch.setenv("OPENAI_BASE_URL", f"{server}/slow")

    async def go():
        said = []

        async def drain():
            async for event in relay(providers.stream("openai", REQUEST), 1, 1):
                said.append(event)
        turn = asyncio.create_task(drain())
        while len(said) < 2:
            await asyncio.sleep(0.02)
        t0 = time.monotonic()
        turn.cancel()
        await turn
        assert time.monotonic() - t0 < 1
        return said

    *_, message, end = asyncio.run(go())
    assert message.message == assistant(Text(text="partial text"))
    assert end == TurnEnd(run=1, turn=1, stop="aborted")


def test_kernel(server, akern):
    bot = akern(AKERN_PROVIDER="openai", AKERN_MODEL="test-model", OPENAI_API_KEY="sk-test",
                 OPENAI_BASE_URL=f"{server}/text")
    bot.type("hi")
    end = bot.wait_for(lambda e: e["type"] == "run_end")
    bot.finish()
    assert end["reason"] == "done"
    [answer] = [m for m in bot.of("message") if m["source"] == "assistant"]
    assert answer["message"]["content"] == [{"type": "text", "text": "Hello"}]


def test_no_key(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_BASE_URL", raising=False)

    async def go():
        return [e async for e in relay(providers.stream("openai", REQUEST), 1, 1)]
    error, end = asyncio.run(go())
    assert error.message == "openai: OPENAI_API_KEY is not set" and end.stop == "error"


def test_no_provider():
    async def go():
        return [e async for e in relay(providers.stream("nosuch", REQUEST), 1, 1)]
    error, end = asyncio.run(go())
    assert error.message == "no provider: nosuch" and end.stop == "error"
