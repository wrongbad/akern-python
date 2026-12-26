"""openai: a provider for OpenAI's Chat Completions API, or any server that
speaks it (OPENAI_BASE_URL: Ollama, vLLM, OpenRouter, ...). Streams the reply.

    AKERN_PROVIDER=openai AKERN_MODEL=gpt-5 OPENAI_API_KEY=sk-... akern

The model is AKERN_MODEL, else OPENAI_MODEL; AKERN_EFFORT is its reasoning_effort.
"""

import json
import os
from collections.abc import AsyncIterator, Iterator
from dataclasses import dataclass, field
from typing import Any

import httpx

from ..events import (
    ChatMessage, ContentBlock, Event, Image, OtherBlock, Request, Result, Text, TextDelta, Thinking,
    ToolResult, ToolUse, Usage, assistant,
)
from . import ProviderError, failed

STOPS = {"stop": "end_turn", "tool_calls": "tool_use", "function_call": "tool_use",
         "length": "max_tokens", "content_filter": "refusal"}


async def stream(request: Request) -> AsyncIterator[Event]:
    base = os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1")
    key = os.environ.get("OPENAI_API_KEY", "")
    if base.startswith("https://api.openai.com/") and not key:
        raise ProviderError("openai: OPENAI_API_KEY is not set")
    if not (model := request.model or os.environ.get("OPENAI_MODEL", "")):
        raise ProviderError("openai: no model: set AKERN_MODEL or OPENAI_MODEL")

    reply = Reply()
    try:
        async with (httpx.AsyncClient(timeout=httpx.Timeout(30, read=None)) as client,
                    client.stream("POST", f"{base}/chat/completions", json=body(request, model),
                                  headers={"Authorization": f"Bearer {key}"}) as response):
            if response.is_error:
                why = error_message((await response.aread()).decode())
                raise failed(f"openai: {why or f'HTTP {response.status_code}'}", response.status_code)
            async for line in response.aiter_lines():
                for event in reply.read(line):
                    yield event
    except httpx.TransportError as e:  # no connection, or it broke
        raise ProviderError(f"openai: {e or type(e).__name__}", busy=True) from e
    yield reply.result()


def body(request: Request, model: str) -> dict[str, Any]:
    """The request, in Chat Completions' terms: a user message's tool results
    become "tool" messages, and its text and all images one "user" message
    (a "tool" message holds only text)."""
    messages: list[dict[str, Any]] = [{"role": "system", "content": request.system}] if request.system else []
    for message in request.messages:
        messages += chat(message)
    tools = [{"type": "function", "function": {"name": t["name"], "description": t["description"],
                                               "parameters": t["input_schema"]}} for t in request.tools]
    return {"model": model, "stream": True, "stream_options": {"include_usage": True},
            "messages": messages, **({"tools": tools} if tools else {}),
            **({"reasoning_effort": request.effort} if request.effort else {})}


def chat(message: ChatMessage) -> list[dict[str, Any]]:
    text = "\n".join(b.text for b in message.content if isinstance(b, Text))
    if message.role == "assistant":
        said: dict[str, Any] = {"role": "assistant", "content": text or None}
        if uses := message.tool_uses:
            said["tool_calls"] = [{"id": u.id, "type": "function", "function": {
                "name": u.name, "arguments": json.dumps(u.input, separators=(",", ":"))}} for u in uses]
        return [said]
    results = [{"role": "tool", "tool_call_id": b.tool_use_id, "content": b.text}
               for b in message.content if isinstance(b, ToolResult)]
    images = [image for b in message.content if isinstance(b, ToolResult) for image in b.images]
    parts = [part for b in [*images, *message.content] if (part := shown(b))]
    if all(part["type"] == "text" for part in parts):  # a string: every server takes one
        return results + ([{"role": "user", "content": text}] if text else [])
    return results + [{"role": "user", "content": parts}]


def shown(block: ContentBlock) -> dict[str, Any] | None:
    match block:
        case Text(text=text) if text:
            return {"type": "text", "text": text}
        case Image(url=url):
            return {"type": "image_url", "image_url": {"url": url}}
        case OtherBlock(type="image_url"):  # as this API has it already
            return block.model_dump()


@dataclass
class Reply:
    """The reply, as the stream builds it."""

    text: str = ""
    calls: list[dict[str, str]] = field(default_factory=list)
    stop: str | None = None
    usage: dict[str, Any] = field(default_factory=dict)
    errors: str = ""  # what came that is not the stream: an error body, say
    code: int | str | None = None  # and its kind, if it says
    thinking: bool = False

    def read(self, line: str) -> Iterator[Event]:
        """Takes in one line of the stream; yields what it has to show."""
        if line.startswith("data:"):
            data = line.removeprefix("data:").strip()
            try:
                chunk = json.loads(data)
            except json.JSONDecodeError:  # [DONE]
                return
            if error := chunk.get("error"):
                self.errors += error_message(json.dumps({"error": error}))
                self.code = (error.get("code") or error.get("type")) if isinstance(error, dict) else None
                return
            if chunk.get("usage"):
                self.usage = chunk["usage"]
            choice = (chunk.get("choices") or [{}])[0]
            delta = choice.get("delta") or {}
            for call in delta.get("tool_calls") or []:
                self.add(call)
            if reason := choice.get("finish_reason"):
                self.stop = STOPS.get(reason, reason)
            if (delta.get("reasoning_content") or delta.get("reasoning")) and not self.thinking:
                self.thinking = True
                yield Thinking()
            if text := delta.get("content"):
                self.text += text
                yield TextDelta(text=text)
        elif line and not line.startswith((":", "event:", "id:", "retry:")):
            self.errors += line + "\n"

    def add(self, delta: dict[str, Any]) -> None:
        """A piece of a call: by its index; without one, by its id, or the last."""
        index = delta.get("index")
        if index is None:
            ids = [c["id"] for c in self.calls]
            index = ids.index(delta["id"]) if delta.get("id") in ids else (
                len(self.calls) if delta.get("id") else max(len(self.calls) - 1, 0))
        while len(self.calls) <= index:
            self.calls.append({"id": "", "name": "", "arguments": ""})
        call, function = self.calls[index], delta.get("function") or {}
        call["id"] = delta.get("id") or call["id"]
        call["name"] = function.get("name") or call["name"]
        call["arguments"] += function.get("arguments") or ""

    def result(self) -> Result:
        if not self.stop:
            raise failed(f"openai: {error_message(self.errors) or 'the stream ended without a reply'}", self.code)
        uses = [ToolUse(id=c["id"], name=c["name"], input=arguments(c["arguments"])) for c in self.calls]
        stop = "tool_use" if self.stop == "end_turn" and uses else self.stop  # some say "stop" with calls
        cached = (self.usage.get("prompt_tokens_details") or {}).get("cached_tokens") or 0
        usage = Usage(input=(self.usage.get("prompt_tokens") or 0) - cached, cache_read=cached,
                      output=self.usage.get("completion_tokens") or 0)
        return Result(stop=stop, message=assistant(*([Text(text=self.text)] if self.text else []), *uses),
                      usage=usage)


def arguments(text: str) -> dict[str, Any]:
    try:
        return json.loads(text) if text else {}
    except json.JSONDecodeError:
        return {}


def error_message(body: str) -> str:
    """An error body's message: {"error": {"message": ...}}, {"error": "..."}, or the body."""
    try:
        error = json.loads(body)["error"]
        return error.get("message") or json.dumps(error) if isinstance(error, dict) else str(error)
    except (ValueError, KeyError, TypeError):
        return body.strip()
