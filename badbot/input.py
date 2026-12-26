"""Input: the head of the bus, where what is typed comes in. A plain line is a
send; a line starting with { is a command, an event as it is; at the end of
stdin, eof. It runs as the kernel's first worker."""

import asyncio
import os
import threading
from collections.abc import AsyncIterator
from contextlib import suppress

from pydantic import ValidationError

from .events import Eof, Error, Event, Hello, Send
from .session import Session


async def typed(session: Session, fd: int = 0) -> AsyncIterator[Event]:
    yield Hello(session=str(session.path), provider=session.provider, model=session.model)
    async for line in lines(fd):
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


async def lines(fd: int) -> AsyncIterator[str]:
    """A file's lines, as they come. A thread reads them, so the loop never waits
    on the file; and reads the raw fd, so it never holds a lock at exit."""
    loop = asyncio.get_running_loop()
    chunks: asyncio.Queue[bytes] = asyncio.Queue()

    def put(chunk: bytes):
        with suppress(RuntimeError):  # the loop has closed
            loop.call_soon_threadsafe(chunks.put_nowait, chunk)

    def read():
        with suppress(OSError):
            while chunk := os.read(fd, 65536):
                put(chunk)
        put(b"")  # the end

    threading.Thread(target=read, daemon=True).start()
    buffer = b""
    while chunk := await chunks.get():
        *complete, buffer = (buffer + chunk).split(b"\n")
        for line in complete:
            yield line.decode(errors="replace")
    if buffer:
        yield buffer.decode(errors="replace")
