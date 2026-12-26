"""The tools: they run every call an assistant message asks for, each in a
worker, and kill one on cancel (the inbox decides which), and all at exit. They
know nothing of the model: they see tool_use blocks, and run them.

Each call runs in a process group of its own, so killing it kills all it
started, whatever has become of its parent.
"""

import asyncio
import os
import signal
import time
from collections.abc import AsyncIterator
from contextlib import suppress
from pathlib import Path

from .events import Block, Cancel, Event, Hurry, Job, Message, Text, ToolResult, ToolStart, ToolUse
from .kernel import Bus
from .session import Session

SHELL = {
    "name": "shell",
    "description": (
        "Run a command with bash, stdout and stderr together. The result's first line is "
        "[exit N], or [killed] if it was stopped; the output follows. Each call is a fresh "
        "shell in the working directory. You get the result when the command ends, unless "
        "wait runs out or a message arrives first: then it goes on as a job, and its result "
        "arrives later as a message of its own."
    ),
    "input_schema": {
        "type": "object",
        "properties": {
            "command": {"type": "string", "description": "The command line, as you would type it."},
            "wait": {"type": "number", "minimum": 0, "description": (
                "Seconds to wait before it goes on as a job; 0 for a server or anything you "
                "need not wait for. By default, until it ends.")},
        },
        "required": ["command"],
    },
}
TOOLS = [SHELL]
LIMIT = 100_000  # bytes of output in a result; all of it is in the call's file
GRACE = 2.0  # seconds from SIGTERM to SIGKILL; and a hurried call's, before it is a job


async def tools(bus: Bus, session: Session) -> AsyncIterator[Event]:
    running: dict[str, Call] = {}
    async for event in bus:
        match event:
            case Message(source="assistant", message=message):
                for use in message.tool_uses:
                    yield ToolStart(call=use.id, name=use.name, input=use.input)
                    call = running[use.id] = Call(use, session.output(use.id))
                    call.task = bus.spawn(call.run())
                    if isinstance(wait := use.input.get("wait"), int | float):
                        bus.spawn(call.job_after(wait))
            case Hurry():  # a message waits: a call still running in a moment goes on as a job
                for call in running.values():
                    bus.spawn(call.job_after(GRACE))
            case Cancel(call=id) if id in running:
                running[id].kill()
            case Block(call=id):
                running.pop(id, None)
    await asyncio.gather(*(call.end() for call in running.values()))


class Call:
    def __init__(self, use: ToolUse, output: Path):
        self.use, self.output = use, output
        self.task: asyncio.Task | None = None
        self.process: asyncio.subprocess.Process | None = None
        self.status: str | None = None  # how it ended, once it has
        self.killed = False
        self.job = False  # it went on as one

    async def run(self) -> AsyncIterator[Event]:
        """Worker: the call, from its start to its block."""
        start = time.monotonic()
        command = self.use.input.get("command")
        if self.use.name != "shell":
            self.status = self.fail(f"no tool named {self.use.name}")
        elif not command or not isinstance(command, str):
            self.status = self.fail("no command given")
        else:
            self.status = await self.shell(command)
        yield Block(call=self.use.id, block=self.result(time.monotonic() - start))

    async def shell(self, command: str) -> str:
        with self.output.open("wb") as out:
            self.process = await asyncio.create_subprocess_exec(
                "bash", "-c", command, stdin=asyncio.subprocess.DEVNULL, stdout=out,
                stderr=asyncio.subprocess.STDOUT, process_group=0)
        if self.killed:  # cancelled before it started
            self.kill()
        code = await self.process.wait()
        if self.killed and (code < 0 or code > 128):
            return "killed"
        return f"exit {code if code >= 0 else 128 - code}"

    def fail(self, why: str) -> str:
        self.output.write_text(why + "\n")
        return "not run"

    def result(self, ran: float) -> ToolResult:
        size = self.output.stat().st_size
        with self.output.open("rb") as f:
            output = f.read(LIMIT).decode(errors="replace")
        head = f"[{self.status}]"
        if size > LIMIT:
            head = f"[{self.status}; cut at {LIMIT} of {size} bytes, all of it in {self.output}]"
        return ToolResult(tool_use_id=self.use.id, content=[Text(text=f"{head}\n{output}")],
                          name=self.use.name, status=self.status, ran=round(ran, 1))

    async def job_after(self, seconds: float) -> AsyncIterator[Event]:
        """Worker: a timer. If the call still runs when it goes off, it goes on
        as a job (once)."""
        await asyncio.sleep(seconds)
        if self.status is None and not self.job:
            self.job = True
            yield Job(call=self.use.id)

    def kill(self) -> None:
        """SIGTERM to the call's process group, and a moment on, SIGKILL to
        whatever is left in it. A call that has not started is killed as it does."""
        if self.status:  # over already
            return
        self.killed = True
        if self.process:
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
