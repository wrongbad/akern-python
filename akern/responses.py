"""One Responses stream per turn, locally or over HTTP."""

import asyncio
import os
from contextlib import aclosing

LONGEST = 30 * 60  # maximum retry delay in seconds

BUSY = (
    "rate_limit_error",
    "rate_limit_exceeded",
    "overloaded_error",
    "api_error",
    "server_error",
)


class ProviderError(Exception):
    """A turn that failed. Busy: asking again in a moment may help."""

    def __init__(self, message: str, busy: bool = False, code=None):
        super().__init__(message)
        self.busy = busy
        self.code = code


def failed(message: str, code: int | str | None) -> ProviderError:
    """The error a server gave: its message, and its HTTP status or the name of its kind."""
    if isinstance(code, int):
        busy = code in (408, 409, 429) or code >= 500
    else:
        busy = code in BUSY
    why = message.lower()
    return ProviderError(message, busy or "overloaded" in why or "in-flight" in why, code)


def finish(response):
    output = response["output"]
    status = response["status"]
    if status == "incomplete":
        reason = (response.get("incomplete_details") or {}).get("reason")
        stop = "refusal" if reason == "content_filter" else "max_tokens"
        output = [item for item in output if item["type"] != "function_call"]
    elif status != "completed":
        raise ProviderError(f"unexpected response status {status}")
    elif any(
        i.get("status", "completed") != "completed" for i in output if i["type"] == "function_call"
    ):
        raise ProviderError("incomplete function call")
    elif any(i["type"] == "function_call" for i in output):
        stop = "tool_use"
    elif any(
        p["type"] == "refusal" for i in output if i["type"] == "message" for p in i["content"]
    ):
        stop = "refusal"
    else:
        stop = "end_turn"
    usage = response.get("usage") or {}
    details = usage.get("input_tokens_details") or {}
    read, written = details.get("cached_tokens") or 0, details.get("cache_write_tokens") or 0
    counts = {
        "input": (usage.get("input_tokens") or 0) - read - written,
        "cache_read": read,
        "cache_write": written,
        "output": usage.get("output_tokens") or 0,
    }
    return output, {"stop": stop, "usage": counts, "limit": response.get("context_window")}


async def respond(request, say):
    if os.environ.get("AKERN_BASE_URL"):
        from .http import stream
    else:
        from akern_proxy import stream

    wait, said, started = 1, "", False
    try:
        while True:
            try:
                async with aclosing(stream(request)) as events:
                    async for event in events:
                        match event["type"]:
                            case "response.output_text.delta" | "response.refusal.delta":
                                started = True
                                said += event["delta"]
                                say("text_delta", text=event["delta"])
                            case "response.output_item.added":
                                started = True
                                if event["item"]["type"] == "reasoning":
                                    say("thinking")
                            case "response.completed" | "response.incomplete":
                                response = event["response"]
                                if response["status"] != event["type"].split(".")[1]:
                                    raise ProviderError("inconsistent response status")
                                output, end = finish(response)
                                for item in output:
                                    if item["type"] == "reasoning":
                                        summary = "\n".join(
                                            part["text"] for part in item.get("summary") or []
                                            if isinstance(part, dict) and part.get("type") == "summary_text"
                                            and isinstance(part.get("text"), str)
                                        )
                                        if summary:
                                            say("thinking", summary=summary)
                                if not said:
                                    for item in output:
                                        if item["type"] == "message":
                                            for part in item["content"]:
                                                if value := part.get("text") or part.get("refusal"):
                                                    say("text_delta", text=value)
                                return output, end
                            case "error" | "response.failed":
                                error = event.get("response", event).get("error") or event
                                raise failed(
                                    error.get("message") or "request failed",
                                    event.get("status") or error.get("code") or error.get("type"),
                                )
                raise ProviderError("the stream ended without a reply")
            except ProviderError as e:
                if started or not e.busy or wait > LONGEST:
                    raise
                say("retry", seconds=wait, message=str(e))
                await asyncio.sleep(wait)
                wait *= 2
    except asyncio.CancelledError:
        partial = [{"type": "message", "role": "assistant", "content": said}] if said else []
        return partial, {"stop": "aborted", "usage": {}, "limit": None}
