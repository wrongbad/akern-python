"""Input: the head of the bus, where what is typed comes in. A plain line is a
send; a line starting with { is a command, an event as it is; at the end of
stdin, eof. It runs as the kernel's first worker."""

import asyncio
import os
import sys
import threading
from collections.abc import AsyncIterator, Iterator
from contextlib import suppress

from pydantic import ValidationError

from .events import Eof, Error, Event, Hello, Send
from .session import Session


async def typed(session: Session) -> AsyncIterator[Event]:
    yield Hello(session=str(session.path), provider=session.provider, model=session.model)
    at_terminal = sys.stdin.isatty() and sys.stdout.isatty()
    async for line in threaded(edited(session) if at_terminal else piped(0)):
        if event := command(line):
            yield event
    yield Eof()


def command(line: str) -> Event | None:
    if not line:
        return None
    if not line.startswith("{"):
        return Send(content=line)
    try:
        return Event.parse(line)
    except (ValueError, ValidationError):  # ValueError: not JSON; ValidationError: not this event
        return Error(where="command", message="not an event: " + line[:200])


def edited(session: Session) -> Iterator[str]:
    """The lines a person types, edited as in a shell: up brings back those
    typed before, in this session, resumed too."""
    import readline
    for event in session.history:
        if isinstance(event, Send) and isinstance(event.content, str) and "\n" not in event.content:
            readline.add_history(event.content)
    with suppress(EOFError):
        while True:
            yield input()


def piped(fd: int) -> Iterator[str]:
    """A file's lines, as they come; from the raw fd, so no lock is held at exit."""
    buffer = b""
    while chunk := os.read(fd, 65536):
        *complete, buffer = (buffer + chunk).split(b"\n")
        for line in complete:
            yield line.decode(errors="replace")
    if buffer:
        yield buffer.decode(errors="replace")


async def threaded(lines: Iterator[str]) -> AsyncIterator[str]:
    """The lines, read in a thread, so the loop never waits for them."""
    loop = asyncio.get_running_loop()
    queue: asyncio.Queue[str | None] = asyncio.Queue()

    def read():
        with suppress(RuntimeError):  # the loop has closed
            with suppress(OSError):  # the terminal has gone
                for line in lines:
                    loop.call_soon_threadsafe(queue.put_nowait, line)
            loop.call_soon_threadsafe(queue.put_nowait, None)  # the end

    threading.Thread(target=read, daemon=True).start()
    while (line := await queue.get()) is not None:
        yield line
