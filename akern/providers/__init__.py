"""Providers: a provider is asked a Request, and streams one turn of a model's
answer: events to show (text_delta, error, ...) as they come, and last, its
Result: the assistant message, and why it stopped.

AKERN_PROVIDER=NAME runs NAME.py, here: a module with

    async def stream(request: Request) -> AsyncIterator[Event]

A provider need not handle being stopped: the model actor cancels it, and keeps
the text it streamed. One that fails raises: the turn ends in error, saying why.
"""

import importlib
from collections.abc import AsyncIterator

from ..events import Event, Request


class ProviderError(Exception):
    """A turn that failed. Rejected: for what was asked, so asking the same again
    fails again; otherwise (no network, a bad key) the request was not at fault."""

    def __init__(self, message: str, rejected: bool = False):
        super().__init__(message)
        self.rejected = rejected


async def stream(name: str, request: Request) -> AsyncIterator[Event]:
    """One turn of the provider NAME."""
    try:
        module = importlib.import_module(f"{__name__}.{name}") if name.isidentifier() else None
    except ModuleNotFoundError:
        module = None
    if not module:
        raise ProviderError(f"no provider: {name}")
    async for event in module.stream(request):
        yield event
