"""Adapt Chat Completions streams, including OpenRouter reasoning extensions."""

import json
from contextlib import suppress

import httpx

from .bridge import ProviderError, failed, item_for

STOPS = {
    "stop": "end_turn",
    "tool_calls": "tool_use",
    "function_call": "tool_use",
    "length": "max_tokens",
    "content_filter": "refusal",
}


limits = {}  # by model: the tokens its context holds, or None if the server does not say


async def limit(client, base, headers, model) -> int | None:
    """OpenAI does not say; OpenRouter and llama.cpp do, and vLLM, by another name."""
    key = (base, model)
    if key not in limits:
        limits[key] = None
        with suppress(httpx.HTTPError, ValueError, KeyError):
            response = await client.get(f"{base}/models", headers=headers, timeout=10)
            for m in response.json()["data"]:
                if m["id"] == model:
                    limits[key] = m.get("context_length") or m.get("max_model_len")
    return limits[key]


def add(calls, piece):
    """A piece of a call: by its index; without one, by its id, or the last."""
    index, id = piece.get("index"), piece.get("id")
    if index is None:
        ids = [c["id"] for c in calls]
        if id:
            index = ids.index(id) if id in ids else len(calls)
        else:
            index = max(len(calls) - 1, 0)
    if type(index) is not int or not 0 <= index < 4096:
        raise ValueError("invalid tool call index")
    while len(calls) <= index:
        calls.append({"id": "", "name": "", "arguments": ""})
    call, function = calls[index], piece.get("function") or {}
    call["id"] = id or call["id"]
    call["name"] = function.get("name") or call["name"]
    call["arguments"] += function.get("arguments") or ""


def think(thoughts, delta):
    """A piece of what it thinks, by the name its server has for that. All that came is
    sent back the same way, even if empty: a model goes on from it after a call, and
    some servers insist."""
    for name in "reasoning_content", "reasoning":
        if (piece := delta.get(name)) is not None:
            thoughts[name] = thoughts.get(name, "") + piece
    if (pieces := delta.get("reasoning_details")) is not None:  # OpenRouter's
        details = thoughts.setdefault("reasoning_details", [])
        for piece in pieces:
            key = {"reasoning.text": "text", "reasoning.summary": "summary"}.get(piece.get("type"))
            last = details[-1] if details else {}
            if key and last.get("type") == piece["type"] and not last.get("signature"):
                last[key] = (last.get(key) or "") + (piece.get(key) or "")
                for name, value in piece.items():  # its signature comes last
                    if last.get(name) is None:
                        last[name] = value
            else:  # a new one; or encrypted, which comes whole
                details.append(piece)


def joined(content) -> str:
    return "\n".join(b["text"] for b in content if b["type"] == "text")


def image(source) -> dict:
    url = (
        source["url"]
        if source["type"] == "url"
        else f"data:{source['media_type']};base64,{source['data']}"
    )
    return {"type": "image_url", "image_url": {"url": url}}


def chat(message) -> list:
    """A message, in Chat Completions' terms: a user message's tool results become
    "tool" messages, which hold only text; its text and all images, one "user" message."""
    content = message["content"]
    results = [b for b in content if b["type"] == "tool_result"]
    if message["role"] == "assistant":
        said = {
            "role": "assistant",
            "content": joined(content) or None,
            **message.get("openai", {}),
        }
        if uses := [b for b in content if b["type"] == "tool_use"]:
            said["tool_calls"] = [
                {
                    "id": u["id"],
                    "type": "function",
                    "function": {
                        "name": u["name"],
                        "arguments": u["arguments"],
                    },
                }
                for u in uses
            ]
        return [said]
    out = [
        {"role": "tool", "tool_call_id": r["tool_use_id"], "content": joined(r["content"])}
        for r in results
    ]
    images = [
        image(b["source"])
        for part in [*(r["content"] for r in results), content]
        for b in part
        if b["type"] == "image"
    ]
    text = joined(content)
    if images:
        out.append(
            {"role": "user", "content": images + ([{"type": "text", "text": text}] if text else [])}
        )
    elif text:  # a string: every server takes one
        out.append({"role": "user", "content": text})
    return out


def body(request, model) -> dict:
    messages = [{"role": "system", "content": request["system"]}]
    for message in request["messages"]:
        messages += chat(message)
    tools = [
        {
            "type": "function",
            "function": {
                "name": t["name"],
                "description": t["description"],
                "parameters": t["input_schema"],
            },
        }
        for t in request["tools"]
    ]
    body = {
        "model": model,
        "stream": True,
        "stream_options": {"include_usage": True},
        "messages": messages,
        "tools": tools,
    }
    if request["max_tokens"]:
        body["max_completion_tokens"] = request["max_tokens"]
    if request["effort"]:
        body["reasoning_effort"] = request["effort"]
    return body


def error_message(body: str) -> str:
    """An error body's message: {"error": {"message": ...}}, {"error": "..."}, or the body."""
    try:
        error = json.loads(body)["error"]
        return error.get("message") or json.dumps(error) if isinstance(error, dict) else str(error)
    except ValueError, KeyError, TypeError:
        return body.strip()


async def stream(request, base, key):
    headers = {"Authorization": f"Bearer {key}"} if key else {}  # a local server needs none
    model = request["model"]

    text, calls, stop, usage = "", [], None, {}
    thoughts = {}
    reasoning_sent = False
    # what came that is not the stream: an error body, say; and its kind, if it says
    errors, code = "", None
    try:
        async with (
            httpx.AsyncClient(timeout=httpx.Timeout(30, read=None)) as client,
            client.stream(
                "POST",
                f"{base}/chat/completions",
                json=body(request, model),
                headers=headers,
            ) as response,
        ):
            if response.is_error:
                why = error_message((await response.aread()).decode())
                raise failed(
                    f"openai: {why or f'HTTP {response.status_code}'}", response.status_code
                )
            async for line in response.aiter_lines():
                if not line.startswith("data:"):
                    if line and not line.startswith((":", "event:", "id:", "retry:")):
                        errors += line + "\n"
                    continue
                try:
                    chunk = json.loads(line.removeprefix("data:"))
                except json.JSONDecodeError:
                    if line[5:].strip() != "[DONE]":
                        raise ProviderError("malformed Chat Completions stream") from None
                    continue
                if error := chunk.get("error"):
                    errors += error_message(json.dumps(chunk))
                    code = (
                        (error.get("code") or error.get("type"))
                        if isinstance(error, dict)
                        else None
                    )
                    continue
                usage = chunk.get("usage") or usage
                choice = (chunk.get("choices") or [{}])[0]
                delta = choice.get("delta") or {}
                for piece in delta.get("tool_calls") or []:
                    add(calls, piece)
                if reason := choice.get("finish_reason"):
                    stop = STOPS.get(reason, reason)
                quiet = not any(thoughts.values())
                think(thoughts, delta)
                if quiet and any(thoughts.values()) and not text:
                    yield {"type": "start", "item": {"type": "reasoning"}}
                if said := delta.get("content"):
                    if not text and thoughts:
                        reasoning_sent = True
                        yield {
                            "type": "done",
                            "item": item_for({"type": "chat_reasoning", "fields": thoughts}),
                        }
                    text += said
                    yield {"type": "delta", "text": said, "item": {"type": "message"}}
            holds = await limit(client, base, headers, model)
    except httpx.TransportError as e:  # no connection, or it broke
        raise ProviderError(f"openai: {e or type(e).__name__}", busy=True) from e
    if errors or not stop:
        raise failed(f"openai: {error_message(errors) or 'the stream ended without a reply'}", code)

    if text:
        yield {"type": "done", "item": item_for({"type": "text", "text": text})}
    if thoughts and not reasoning_sent:
        yield {"type": "done", "item": item_for({"type": "chat_reasoning", "fields": thoughts})}
    for call in calls:
        yield {"type": "done", "item": item_for({"type": "tool_use", **call})}
    cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens") or 0
    yield {
        "type": "result",
        "stop": stop,
        "usage": {
            "input": (usage.get("prompt_tokens") or 0) - cached,
            "cache_read": cached,
            "output": usage.get("completion_tokens") or 0,
        },
        "limit": holds,
    }
