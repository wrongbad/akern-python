"""anthropic: a provider for Anthropic's Messages API. Streams the reply.

    AKERN_PROVIDER=anthropic ANTHROPIC_API_KEY=sk-ant-... akern

The model is AKERN_MODEL, else ANTHROPIC_MODEL, else claude-opus-5-6;
AKERN_EFFORT is its effort. Without a key, the SDK looks for a sign-in (ant auth login).
"""

import asyncio
import importlib
import os
from contextlib import suppress

from . import ProviderError, failed, patient

LONGEST = 30 * 60  # seconds: it waits 1, 2, 4... for a busy server, and gives up past this

BETAS = ["server-side-fallback-2026-07-01", "thinking-binding-controls-2026-08-01"]

limits = {}  # by model: the tokens its context holds


def body(request) -> dict:
    return {
        "model": request["model"] or os.environ.get("ANTHROPIC_MODEL") or "claude-opus-5-6",
        "max_tokens": 64000,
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


def said(content) -> list:
    """The reply's blocks, as they are to be sent back; the API takes no empty text."""
    return [b for b in content if b.get("text") != ""]


def used(usage) -> dict:
    return {
        "input": usage.get("input_tokens") or 0,
        "output": usage.get("output_tokens") or 0,
        "cache_read": usage.get("cache_read_input_tokens") or 0,
        "cache_write": usage.get("cache_creation_input_tokens") or 0,
    }


async def ask(request):
    # slow to load: the kernel goes on meanwhile
    sdk = await asyncio.to_thread(importlib.import_module, "anthropic")
    try:
        async with (
            sdk.AsyncAnthropic(max_retries=0) as client,  # patient() tries again
            client.beta.messages.stream(**body(request)) as reply,
        ):
            async for event in reply:
                if event.type == "text":
                    yield {"type": "text_delta", "text": event.text}
                elif event.type == "content_block_start" and event.content_block.type == "thinking":
                    yield {"type": "thinking"}
            message = await reply.get_final_message()
            model = body(request)["model"]
            if model not in limits:
                limits[model] = None
                with suppress(sdk.APIError):
                    about = await client.models.retrieve(model, timeout=10)
                    limits[model] = about.max_input_tokens
    except sdk.APIConnectionError as e:
        raise ProviderError(f"anthropic: {e.__cause__ or e}", busy=True) from e
    except sdk.APIStatusError as e:
        # an error in the stream has the stream's status, 200: its type says which it is
        raise failed(
            f"anthropic: {e.api_message or e}", e.type if e.status_code == 200 else e.status_code
        ) from e
    if not message.stop_reason:
        raise ProviderError("anthropic: the stream ended without a reply")
    yield {
        "type": "result",
        "stop": message.stop_reason,
        "message": {
            "role": "assistant",
            "content": said([b.to_dict() for b in message.content]),
        },
        "usage": used(message.usage.to_dict()),
        "limit": limits[model],
    }


def stream(request):
    return patient(ask, request, LONGEST)
