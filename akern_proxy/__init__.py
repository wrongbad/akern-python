"""Stateless Responses API. A request in, an async iterator of SSE data objects out."""

from contextlib import aclosing

import httpx

from . import config
from .bridge import ProviderError, events, translate


async def stream(request):
    try:
        if (
            request.get("previous_response_id")
            or request.get("conversation")
            or request.get("store")
        ):
            raise ValueError("send the full input with store=false")
        name, sep, model = request["model"].partition("/")
        if not sep:
            raise ValueError("Set AKERN_MODEL to connection/model, e.g. chatgpt/gpt-5.5")
        connection = config.connection(name)
        protocol = connection["protocol"]
        if not model and protocol != "anthropic":
            raise ValueError("Missing model name")
        body = {**request, "model": model, "stream": True, "store": False}
        if protocol == "responses":
            from . import responses

            async with aclosing(responses.stream(body, name, connection)) as source:
                async for event in source:
                    yield event
            return
        unsupported = request.keys() - {
            "model",
            "instructions",
            "input",
            "stream",
            "store",
            "include",
            "prompt_cache_key",
            "tools",
            "tool_choice",
            "reasoning",
            "max_output_tokens",
            "parallel_tool_calls",
        }
        if unsupported:
            raise ValueError(f"unsupported parameter: {min(unsupported)}")
        if request.get("parallel_tool_calls") is False:
            raise ValueError("disabling parallel calls is unsupported")
        if request.get("tool_choice", "auto") != "auto":
            raise ValueError("only automatic tool choice is supported")
        if protocol == "chat":
            from . import chat

            source = chat.stream(
                translate(body, "chat"),
                connection["base_url"].rstrip("/"),
                connection.get("api_key"),
            )
        else:
            from . import anthropic

            source = anthropic.stream(translate(body, "anthropic"), connection)
        async with aclosing(source), aclosing(events(request, source)) as replies:
            async for event in replies:
                yield event
    except httpx.TransportError as e:
        yield {
            "type": "error",
            "message": str(e) or type(e).__name__,
            "code": "server_error",
            "status": 503,
        }
    except (ProviderError, ValueError, KeyError, TypeError, AttributeError, OSError) as e:
        yield {
            "type": "error",
            "message": str(e),
            "code": "provider_error",
            "status": getattr(e, "status", 400),
        }
