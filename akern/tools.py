"""The tools: they run every call an assistant message asks for, each in a
worker, and kill one on cancel (the inbox decides which), and all at exit. They
know nothing of the model: they see tool_use blocks, and run them.

Each call runs in a process group of its own, so killing it kills all it
started, whatever has become of its parent. The model is told the group of one
that goes on as a job, to stop it with a command like any other.
"""

import asyncio
import os
import signal
import time
from collections.abc import AsyncIterator
from contextlib import suppress

from .events import Block, Cancel, Event, Job, Message, ToolResult, ToolStart, ToolUse
from .kernel import Bus
from .output import show
from .session import Session


def shell(program: str) -> dict:
    """The one tool, as the model is told of it."""
    return {
        "name": "shell",
        "description": (
            f"Run a command with {program}, in a fresh shell in the working directory. The result's first "
            "line is [exit N], or [killed] if it was stopped; then stdout and stderr, together. "
            "If they are an image (PNG, JPEG, GIF or WebP), you see it: cat shot.png"
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "command": {"type": "string", "description": "The command line, as you would type it."},
                "wait": {"type": "number", "minimum": 0, "description": (
                    "Seconds to wait before it goes on as a job; 0 for at once. By default, until it ends.")},
            },
            "required": ["command"],
        },
    }


GRACE = 2.0  # seconds from SIGTERM to SIGKILL


async def tools(bus: Bus, session: Session) -> AsyncIterator[Event]:
    running: dict[str, Call] = {}
    async for event in bus:
        match event:
            case Message(source="assistant", message=message):
                for use in message.tool_uses:
                    call = running[use.id] = Call(use, session)
                    await call.start()
                    yield ToolStart(call=use.id, name=use.name, input=use.input, pid=call.pid)
                    call.task = bus.spawn(call.run())
                    if isinstance(wait := use.input.get("wait"), int | float):
                        bus.spawn(call.job_after(wait))
            case Job(call=id) if id in running:  # its timer need not say so too
                running[id].job = True
            case Cancel(call=id) if id in running:
                running[id].kill()
            case Block(call=id):
                running.pop(id, None)
    await asyncio.gather(*(call.end() for call in running.values()))


class Call:
    def __init__(self, use: ToolUse, session: Session):
        self.use, self.program, self.output = use, session.shell, session.output(use.id)
        self.began = time.monotonic()
        self.task: asyncio.Task | None = None
        self.process: asyncio.subprocess.Process | None = None
        self.status: str | None = None  # how it ended, once it has
        self.killed = False
        self.job = False  # it went on as one

    async def start(self) -> None:
        command = self.use.input.get("command")
        if self.use.name != "shell":
            return self.fail(f"no tool named {self.use.name}")
        if not command or not isinstance(command, str):
            return self.fail("no command given")
        try:
            with self.output.open("wb") as out:
                self.process = await asyncio.create_subprocess_exec(
                    self.program, "-c", command, stdin=asyncio.subprocess.DEVNULL, stdout=out,
                    stderr=asyncio.subprocess.STDOUT, process_group=0)
        except (OSError, ValueError) as e:  # no such shell; a NUL in the command
            self.fail(str(e))

    def fail(self, why: str) -> None:
        self.output.write_text(why + "\n")
        self.status = "not run"

    @property
    def pid(self) -> int | None:
        return self.process.pid if self.process else None

    async def run(self) -> AsyncIterator[Event]:
        """Worker: waits for its end, and says its block."""
        if self.process:
            code = await self.process.wait()
            killed = self.killed and (code < 0 or code > 128)
            self.status = "killed" if killed else f"exit {code if code >= 0 else 128 - code}"
        yield Block(call=self.use.id, block=self.result(time.monotonic() - self.began))

    def result(self, ran: float) -> ToolResult:
        return ToolResult(tool_use_id=self.use.id, content=show(self.output, self.status), name=self.use.name,
                          status=self.status, ran=round(ran, 1))

    async def job_after(self, seconds: float) -> AsyncIterator[Event]:
        """Worker: a timer. If the call still runs when it goes off, it goes on
        as a job (once)."""
        await asyncio.sleep(seconds)
        if self.status is None and not self.job:
            self.job = True
            yield Job(call=self.use.id)

    def kill(self) -> None:
        """SIGTERM to the call's process group, and a moment on, SIGKILL to
        whatever is left in it."""
        if not self.status:  # not over already
            self.killed = True
            self.signal(signal.SIGTERM)
            asyncio.get_running_loop().call_later(GRACE, self.signal, signal.SIGKILL)

    async def end(self) -> None:
        """At exit: killed, and waited for, a moment at most; then what is left goes."""
        self.kill()
        if self.task:
            await asyncio.wait([self.task], timeout=GRACE)
        self.signal(signal.SIGKILL)

    def signal(self, sig: int) -> None:
        if self.process:
            with suppress(ProcessLookupError, PermissionError):
                os.killpg(self.process.pid, sig)
