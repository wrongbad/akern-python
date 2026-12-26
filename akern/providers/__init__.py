"""Providers: a provider is asked a Request, and streams one turn of a model's
answer: events to show (text_delta, error, ...) as they come, and last, its
Result: the assistant message, and why it stopped.

AKERN_PROVIDER=NAME runs NAME.py, here: a module with

    async def stream(request: Request) -> AsyncIterator[Event]

A provider need not handle being stopped: the model actor cancels it, and keeps
the text it streamed. One that fails raises: the turn ends in error, saying why;
or, if the server was only busy, and nothing was said yet, it is asked again.
"""

import asyncio
import importlib
from collections.abc import AsyncIterator

from ..events import Event, Request


TRIES = 5  # 1, 2, 4 and 8 seconds apart


class ProviderError(Exception):
    """A turn that failed. Rejected: for what was asked, so asking the same again
    fails again. Busy: it may well not, in a moment. Otherwise (a bad key, say)
    neither."""

    def __init__(self, message: str, rejected: bool = False, busy: bool = False):
        super().__init__(message)
        self.rejected, self.busy = rejected, busy


def failed(message: str, code: int | str | None) -> ProviderError:
    """The error a server gave: its message, and its HTTP status or the name of its kind."""
    why = message.lower()
    # A 429 is the request's fault if that alone is over the limit: waiting does not help.
    rejected = (code in (400, 413, 422, "invalid_request_error", "request_too_large", "context_length_exceeded")
                or code in (429, "rate_limit_error", "rate_limit_exceeded") and "too large" in why)
    busy = (code in (408, 409, 429, "rate_limit_error", "rate_limit_exceeded", "overloaded_error", "api_error", "server_error")
            or isinstance(code, int) and code >= 500 or "overloaded" in why or "in-flight" in why)
    return ProviderError(message, rejected=rejected, busy=busy and not rejected)


async def stream(name: str, request: Request) -> AsyncIterator[Event]:
    """One turn of the provider NAME."""
    try:
        module = importlib.import_module(f"{__name__}.{name}") if name.isidentifier() else None
    except ModuleNotFoundError:
        module = None
    if not module:
        raise ProviderError(f"no provider: {name}")
    for tried in range(TRIES):
        said = False
        try:
            async for event in module.stream(request):
                said = True
                yield event
            return
        except ProviderError as e:
            if said or not e.busy or tried == TRIES - 1:
                raise
        await asyncio.sleep(2 ** tried)
