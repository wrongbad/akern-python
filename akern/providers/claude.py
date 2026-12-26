"""claude: a provider that asks Claude Code, through the claude CLI on the PATH,
so on its user's Claude subscription. It never touches Claude Code's credentials.

    AKERN_PROVIDER=claude akern

AKERN_MODEL is an alias (fable, opus, sonnet, haiku) or an id, else claude picks;
AKERN_EFFORT is its --effort.

Claude Code's own tools, settings, CLAUDE.md, memory and skills are off. akern's
tool is an MCP server that this module plays on claude's stdin and stdout: when
the model calls it, the turn ends with the calls, and claude waits; the results,
in the next turn's request, answer them.

One claude is kept from turn to turn, as it finds a conversation's prompt cache
only from its own last request. When the request does not go on from what it holds
(a changed context, an interrupted turn), a new one is started, and told all of it.
"""

import asyncio
import atexit
import json
import os
import re
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

from ..events import Event, Request, Result, TextDelta, Thinking
from . import ProviderError, failed
from .anthropic import said, used, wire

PREFIX = "mcp__akern__"  # what claude puts before our tools' names
ARGS = [
    "-p", "--input-format", "stream-json", "--output-format", "stream-json", "--verbose", "--include-partial-messages",
    "--no-session-persistence", "--tools", "", "--strict-mcp-config", "--setting-sources", "", "--disable-slash-commands",
    "--permission-mode", "dontAsk", "--mcp-config", '{"mcpServers":{"akern":{"type":"sdk","name":"akern"}}}',
]
ENV = {"CLAUDE_CODE_DISABLE_CLAUDE_MDS": "1", "CLAUDE_CODE_DISABLE_AUTO_MEMORY": "1", "CLAUDE_CODE_DISABLE_ADVISOR_TOOL": "1",
       "DISABLE_COMPACT": "1", "MCP_TOOL_TIMEOUT": "2147483647", "MAX_MCP_OUTPUT_TOKENS": "1000000000"}
KEPT = ("CLAUDE_CONFIG_DIR", "CLAUDE_CODE_OAUTH_TOKEN", "CLAUDE_CODE_USE_BEDROCK", "CLAUDE_CODE_USE_VERTEX",
        "CLAUDE_CODE_USE_FOUNDRY")  # of its variables: the rest may be those of a Claude Code we run in

kept: "Claude | None" = None  # the one that waits for the next turn


async def stream(request: Request) -> AsyncIterator[Event]:
    global kept
    claude, kept = kept, None
    messages = [named(m, PREFIX.__add__) for m in wire(request.messages)]
    try:
        if not (claude and claude.holds(request, messages)):
            if claude:
                claude.stop()
                claude = None
            fresh = Claude(request)
            await fresh.start()
            claude = fresh
        async for event in claude.turn(messages):
            yield event
        if event.stop in ("tool_use", "end_turn"):  # after anything else, it goes on by itself
            kept = claude
    finally:
        if claude and claude is not kept:
            claude.stop()


class Claude:
    def __init__(self, request: Request):
        self.setup = setup(request)
        self.request = request
        self.held: list[dict[str, Any]] = []  # the conversation, as it has it
        self.asked: dict[str, dict] = {}  # its request for each call that has no result yet, by tool_use id
        self.results: dict[str, dict] = {}  # and the results it has not asked for yet
        self.errors = Path(f"{request.session}.d/claude.err")

    async def start(self) -> None:
        r = self.request
        args = [*ARGS, "--system-prompt", r.system, "--allowedTools", ",".join(PREFIX + t["name"] for t in r.tools),
                *(["--model", r.model] if r.model else []), *(["--effort", r.effort] if r.effort else [])]
        env = {k: v for k, v in os.environ.items() if not k.startswith("CLAUDE") or k in KEPT}
        try:
            with self.errors.open("wb") as errors:
                self.process = await asyncio.create_subprocess_exec(
                    "claude", *args, env=env | ENV, limit=1 << 30,  # a line holds a whole message
                    stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE, stderr=errors)
        except FileNotFoundError:
            raise ProviderError("claude: claude is not on the PATH") from None
        atexit.register(self.stop)
        self.write(type="control_request", request_id="akern", request={"subtype": "initialize", "sdkMcpServers": ["akern"]})

    def stop(self) -> None:
        atexit.unregister(self.stop)
        if self.process.returncode is None:
            self.process.terminate()

    def holds(self, request: Request, messages: list[dict[str, Any]]) -> bool:
        """Whether the request goes on from what it has: with one message more."""
        return self.process.returncode is None and setup(request) == self.setup and messages[:-1] == self.held

    async def turn(self, messages: list[dict[str, Any]]) -> AsyncIterator[Event]:
        """Tells it what is new; yields its reply, as it comes."""
        if not self.held:  # its first: all that was said before, none of which it is to reply to
            for message in messages[:-1]:
                # thinking holds only where it was thought, and claude may put things a little differently
                content = [b for b in message["content"] if b["type"] not in ("thinking", "redacted_thinking")]
                if message["role"] == "assistant":
                    if content:
                        self.write(type="assistant", message={**message, "content": content})
                else:
                    self.write(type="user", message=message, shouldQuery=False)
                    async for line in self.lines():
                        if line["type"] == "result":
                            break
        # What was typed beside the results goes first: claude takes it in with them.
        new = messages[-1]["content"]
        if self.held:
            self.results = {b["tool_use_id"]: b for b in new if b["type"] == "tool_result"}
        if rest := [b for b in new if b.get("tool_use_id") not in self.results]:
            self.write(type="user", message={"role": "user", "content": rest})
        self.answer()

        content: list[dict[str, Any]] = []
        usage: dict[str, Any] = {}
        stop = None
        async for line in self.lines():
            match line:
                case {"type": "stream_event", "event": event, "parent_tool_use_id": None}:
                    match event:
                        case {"type": "message_start", "message": start}:
                            content, usage = [], start["usage"]
                        case {"type": "content_block_start", "content_block": {"type": "thinking"}}:
                            yield Thinking()
                        case {"type": "content_block_delta", "delta": {"type": "text_delta", "text": text}}:
                            yield TextDelta(text=text)
                        case {"type": "message_delta", "delta": delta}:
                            stop, usage = delta["stop_reason"], usage | event["usage"]
                        case {"type": "message_stop"} if stop != "end_turn":
                            break
                case {"type": "assistant", "message": message, "parent_tool_use_id": None}:  # a block, whole
                    content += message["content"]
                case {"type": "result", "is_error": True}:
                    raise wrong(line)
                case {"type": "result"}:  # its turn is over
                    break
        reply = said([named_block(b, lambda name: name.removeprefix(PREFIX)) for b in content])
        self.held = [*messages, *([named(m, PREFIX.__add__) for m in wire([reply])] if reply.content else [])]
        yield Result(stop=stop or "end_turn", message=reply, usage=used(usage))

    async def lines(self) -> AsyncIterator[dict[str, Any]]:
        """What it says; its MCP requests are answered here, but for calls, which wait."""
        while text := await self.process.stdout.readline():
            line = json.loads(text)
            if line["type"] != "control_request":
                yield line
                continue
            match line["request"].get("message"):
                case {"method": "tools/call", "params": params}:
                    self.asked[params["_meta"]["claudecode/toolUseId"]] = line
                    self.answer()
                case {"method": "tools/list"}:
                    self.reply(line, {"tools": [{"name": t["name"], "description": t["description"],
                                                 "inputSchema": t["input_schema"]} for t in self.request.tools]})
                case {"method": "initialize", "params": params}:
                    self.reply(line, {"protocolVersion": params["protocolVersion"], "capabilities": {"tools": {}},
                                      "serverInfo": {"name": "akern", "version": "1"}})
                case _:
                    self.reply(line, {})
        why = self.errors.read_text(errors="replace").strip()
        raise ProviderError(f"claude: {why or 'it ended without a reply'}")

    def answer(self) -> None:
        """Answers each call that it has asked for and that has a result."""
        for id in self.asked.keys() & self.results.keys():
            result = self.results.pop(id)
            self.reply(self.asked.pop(id), {"isError": result["is_error"], "content": [mcp(b) for b in result["content"]]})

    def reply(self, line: dict[str, Any], result: dict[str, Any]) -> None:
        self.write(type="control_response", response={
            "subtype": "success", "request_id": line["request_id"], "response": {
                "mcp_response": {"jsonrpc": "2.0", "id": line["request"]["message"].get("id", 0), "result": result}}})

    def write(self, **line: Any) -> None:
        self.process.stdin.write(json.dumps(line).encode() + b"\n")


def setup(request: Request) -> tuple:
    """What a claude is started with, and keeps."""
    return request.model, request.effort, request.system, request.tools


def named(message: dict[str, Any], name) -> dict[str, Any]:
    return {**message, "content": [named_block(b, name) for b in message["content"]]}


def named_block(block: dict[str, Any], name) -> dict[str, Any]:
    return {**block, "name": name(block["name"])} if block["type"] == "tool_use" else block


def mcp(block: dict[str, Any]) -> dict[str, Any]:
    """A result's block, in MCP's terms."""
    if block["type"] == "text":
        return {"type": "text", "text": block["text"]}
    return {"type": "image", "data": block["source"]["data"], "mimeType": block["source"]["media_type"]}


def wrong(result: dict[str, Any]) -> ProviderError:
    """Its result line, when its turn failed. It has tried again already."""
    why = result.get("result") or "; ".join(result.get("errors") or []) or "it ended its turn without a reply"
    status = re.search(r"API Error: (\d{3})", why)
    error = failed(f"claude: {why}", int(status[1]) if status else None)
    return ProviderError(str(error), rejected=error.rejected or "too long" in why)
