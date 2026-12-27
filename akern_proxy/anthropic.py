"""Anthropic Messages via the API or a fresh Claude CLI process."""

import asyncio
import importlib
import os
from contextlib import aclosing, suppress

from .bridge import ProviderError, failed, item_for
from .claude.account import Account
from .claude.claude import Claude, Failed, Reply
from .claude.messages import Refused, parse

BETAS = ["server-side-fallback-2026-07-01", "thinking-binding-controls-2026-08-01"]

limits = {}  # by model: the tokens its context holds


def body(request) -> dict:
    return {
        "model": request["model"] or "claude-opus-5-6",
        "max_tokens": request["max_tokens"] or 64000,
        "system": request["system"],
        "messages": [{"role": m["role"], "content": m["content"]} for m in request["messages"]],
        "tools": request["tools"],
        # A thinking block holds only for the very conversation it was thought in,
        # and the model may edit that: what no longer holds is dropped, not refused.
        "thinking": {
            "type": "adaptive",
            "block_binding": {"prefix_mismatch_behavior": "drop_block"},
        },
        **({"output_config": {"effort": request["effort"]}} if request["effort"] else {}),
        "cache_control": {"type": "ephemeral"},
        "fallbacks": "default",  # what one model declines, another may answer
        "betas": BETAS,
    }


def used(usage) -> dict:
    return {
        "input": usage.get("input_tokens") or 0,
        "output": usage.get("output_tokens") or 0,
        "cache_read": usage.get("cache_read_input_tokens") or 0,
        "cache_write": usage.get("cache_creation_input_tokens") or 0,
    }


async def api(params, reply, connection):
    sdk = await asyncio.to_thread(importlib.import_module, "anthropic")
    try:
        # Do not forward unrelated credentials in the SDK's ambient custom headers.
        omit = {
            line.split(":", 1)[0].strip(): sdk.omit
            for line in os.getenv("ANTHROPIC_CUSTOM_HEADERS", "").splitlines()
            if ":" in line
        }
        async with sdk.AsyncAnthropic(
            max_retries=0,
            http_client=sdk.DefaultAsyncHttpxClient(follow_redirects=False),
            api_key=connection["api_key"],
            base_url=connection["base_url"],
            default_headers=omit,
        ) as client:
            async with await client.beta.messages.create(**params, stream=True) as events:
                async for raw in events:
                    event = raw.to_dict()
                    reply.add(event)
                    yield event
            model = params["model"]
            if model not in limits:
                limits[model] = None
                with suppress(sdk.APIError):
                    about = await client.models.retrieve(model, timeout=10)
                    limits[model] = about.max_input_tokens
    except sdk.APIConnectionError as e:
        raise ProviderError(f"anthropic: {e.__cause__ or e}", busy=True) from e
    except sdk.APIStatusError as e:
        raise failed(
            f"anthropic: {e.api_message or e}", e.type if e.status_code == 200 else e.status_code
        ) from e


account = None
lock = asyncio.Lock()


async def cli(params, reply):
    global account
    try:
        setup, conversation = parse(params, ",".join(params.pop("betas")))
        async with lock:
            if account is None:
                fresh = Account()
                await fresh.prepare()
                account = fresh
        claude = Claude(setup, account.config)
        claude.reply = reply
        try:
            await claude.start()
            async for event in claude.turn(conversation):
                yield event
            limits[params["model"]] = claude.limit
        finally:
            await claude.stop()
    except Refused as e:
        raise ProviderError(str(e)) from e
    except Failed as e:
        raise failed(str(e), e.status) from e


async def stream(request, connection):
    params = body(request)
    reply = Reply()
    source = (
        cli(params, reply) if connection["protocol"] == "claude" else api(params, reply, connection)
    )
    async with aclosing(source) as events:
        async for event in events:
            match event["type"]:
                case "content_block_start":
                    block = event["content_block"]
                    if block["type"] in ("thinking", "redacted_thinking"):
                        yield {"type": "start", "item": {"type": "reasoning"}}
                case "content_block_delta" if event["delta"]["type"] == "text_delta":
                    yield {
                        "type": "delta",
                        "item": {"type": "message"},
                        "text": event["delta"]["text"],
                    }
                case "content_block_stop":
                    block = reply.message["content"][event["index"]]
                    if block.get("text") != "":
                        yield {"type": "done", "item": item_for(block)}
    message = reply.message
    if not message or not message.get("stop_reason"):
        raise ProviderError("anthropic: the stream ended without a reply")
    yield {
        "type": "result",
        "stop": message["stop_reason"],
        "usage": used(message["usage"]),
        "limit": limits.get(params["model"]),
    }
