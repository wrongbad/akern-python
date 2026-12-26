"""Providers: a provider is asked a Request, and streams one turn of a model's
answer, as dicts: to show as they come, {"type": "text_delta", "text": ...} and
{"type": "thinking"}; and last, {"type": "result", "stop": ...,
"message": {"role": "assistant", "content": [...]},
"usage": {"input": ..., "output": ..., "cache_read": ..., "cache_write": ...},
"limit": the tokens its context holds, if it knows}.
The request is a dict too: model, effort ("" for its own default), session,
system, messages and tools, the last two as Anthropic's API has them.

A provider may add a field of its own to its message, named after itself, with whatever
it wants back in later requests. So it takes only what it knows from a message: role,
content, and its own field, as others may be there from other providers.

AKERN_PROVIDER=NAME runs NAME.py, here: a module with

    async def stream(request)

A provider need not handle being stopped: the model actor cancels it, and keeps
the text it streamed. One that fails raises: the turn ends in error, saying why;
patient() asks a busy server again, for as long as the provider says.
"""

import asyncio

BUSY = (
    "rate_limit_error",
    "rate_limit_exceeded",
    "overloaded_error",
    "api_error",
    "server_error",
)


class ProviderError(Exception):
    """A turn that failed. Busy: asking again in a moment may help."""

    def __init__(self, message: str, busy: bool = False):
        super().__init__(message)
        self.busy = busy


def failed(message: str, code: int | str | None) -> ProviderError:
    """The error a server gave: its message, and its HTTP status or the name of its kind."""
    if isinstance(code, int):
        busy = code in (408, 409, 429) or code >= 500
    else:
        busy = code in BUSY
    why = message.lower()
    return ProviderError(message, busy or "overloaded" in why or "in-flight" in why)


async def patient(ask, request, longest):
    """Asks; and while the server is busy, and has said nothing yet, asks again after 1
    second, 2, 4, and so on, until the next wait would be longer than the longest."""
    wait = 1
    while True:
        said = False
        try:
            async for event in ask(request):
                said = True
                yield event
            return
        except ProviderError as e:
            if said or not e.busy or wait > longest:
                raise
            yield {"type": "retry", "seconds": wait, "message": str(e)}
        await asyncio.sleep(wait)
        wait *= 2
