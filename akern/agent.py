"""The agent: everything that happens is an event, a dict with a type, on one bus.
Bus.say() puts one on it; Bus.run() writes each in the session file, and has each
actor hear it, in that order. Nothing that hears waits: what takes time (the model's
turn, a command, a timer) is a worker, a task that says what comes of it.

    S                           every event, one per line: resuming is reading it again
    S.d/context.jsonl           what the model is sent, one message per line: its to edit
    S.d/context.jsonl.ok        the same, after the last turn that did not fail
    S.d/context.jsonl.failed    the last one whose turn did
    S.d/request.json            the last request
    S.d/calls/ID.out            all that a call printed
"""

import asyncio
import base64
import importlib
import json
import os
import re
import signal
import sys
import tempfile
from contextlib import suppress
from pathlib import Path

from . import providers
from .prompt import shell_tool, system_prompt

PROVIDER = os.environ.get("AKERN_PROVIDER") or "openai"
MODEL = os.environ.get("AKERN_MODEL", "")
EFFORT = os.environ.get("AKERN_EFFORT", "")
SHELL = os.environ.get("AKERN_SHELL") or "bash"
GRACE = 2  # seconds from SIGTERM to SIGKILL
IMAGES = {  # by how they begin
    "image/png": rb"\x89PNG\r\n\x1a\n",
    "image/jpeg": rb"\xff\xd8\xff",
    "image/gif": rb"GIF8[79]a",
    "image/webp": rb"(?s)RIFF....WEBP",
}

if sys.argv[1:]:
    session = Path(sys.argv[1]).absolute()
else:
    session = Path(tempfile.mkstemp(prefix="akern-session-")[1])
dir = Path(f"{session}.d")
context = dir / "context.jsonl"
good = dir / "context.jsonl.ok"
failed = dir / "context.jsonl.failed"
(dir / "calls").mkdir(parents=True, exist_ok=True)

history = []  # the session, as it was when we started
for line in session.read_bytes().split(b"\n") if session.exists() else []:
    with suppress(ValueError):  # half a line, from a crash
        history.append(json.loads(line))


def dump(value) -> bytes:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":")).encode(errors="replace")


class Bus:
    """Every event, in one order, to every actor. And the workers, which say theirs."""

    def __init__(self):
        self.events = asyncio.Queue()
        self.workers = asyncio.TaskGroup()  # a bug in one ends them all, and akern

    def say(self, type, **fields):
        self.events.put_nowait({"type": type, **fields})

    async def run(self, *actors):
        """Until exit."""
        with session.open("ab", buffering=0) as log:
            while True:
                event = await self.events.get()
                log.write(dump(event) + b"\n")
                for actor in actors:
                    await actor(event)
                if event["type"] == "exit":
                    return


bus = Bus()


class Message:
    """What the conversation is made of: {"role": ..., "content": [block, ...]}, a dict
    as Anthropic's API has it."""

    @staticmethod
    def text(text) -> dict:
        return {"type": "text", "text": text}

    @staticmethod
    def blocks(content) -> list:
        """Content may be a plain string, as APIs allow, and as one writes by hand."""
        return [Message.text(content)] if isinstance(content, str) else content

    @staticmethod
    def uses(message) -> list:
        return [b for b in message["content"] if b["type"] == "tool_use"]


class Call:
    """A command, in a session of its own: killing it kills all it started, and it has no
    terminal, where asking for a password would wait for good."""

    def __init__(self, use):
        self.id, self.name, self.input = use["id"], use["name"], use["input"]
        name = re.sub(r"[^A-Za-z0-9_-]", "_", self.id)  # an id comes from a model
        self.output = dir / "calls" / f"{name}.out"
        self.patience = asyncio.timeout(None)  # when it is over, it goes on as a job
        self.process = None
        self.result = None  # its answer: what it printed, or a note

    def say(self, type, **fields):
        bus.say(type, call=self.id, name=self.name, input=self.input, **fields)

    def answer(self, *content) -> dict:
        return {"type": "tool_result", "tool_use_id": self.id, "content": list(content)}

    def hurry(self):
        with suppress(RuntimeError):  # it has not started yet, or is over
            self.patience.reschedule(0)

    def printed(self, status) -> list:
        """What it printed, as the model sees it: text, all of it, or an image; anything
        else is only named."""
        data = self.output.read_bytes()
        for kind, magic in IMAGES.items():
            if re.match(magic, data):
                encoded = base64.b64encode(data).decode()
                source = {"type": "base64", "media_type": kind, "data": encoded}
                note = Message.text(f"[{status}]\n[{kind}, {len(data)} bytes]")
                return [note, {"type": "image", "source": source}]
        shown = data.decode(errors="replace")
        if "\0" in shown or shown.count("\ufffd") * 8 > len(shown):  # a stray byte is still text
            shown = f"[{len(data)} bytes, not text, not shown. It is in {self.output}]"
        return [Message.text(f"[{status}]\n{shown}")]

    async def kill(self):
        """SIGTERM to all it started, and in a moment, SIGKILL to what is left."""
        with suppress(ProcessLookupError, PermissionError):  # none is
            os.killpg(self.process.pid, signal.SIGTERM)
            try:
                for _ in range(20):
                    await asyncio.sleep(GRACE / 20)
                    os.killpg(self.process.pid, 0)  # is any?
            finally:
                os.killpg(self.process.pid, signal.SIGKILL)

    async def live(self):
        """Worker: from its start to its end. Cancelled, it is killed."""
        status = "not run"
        try:
            if self.name != "shell":
                raise ValueError(f"no tool named {self.name}")
            if not self.input.get("command"):
                raise ValueError("no command given")
            self.patience = asyncio.timeout(self.input.get("wait"))
            with self.output.open("wb") as out:
                self.process = await asyncio.create_subprocess_exec(
                    SHELL,
                    "-c",
                    self.input["command"],
                    stdin=asyncio.subprocess.DEVNULL,
                    stdout=out,
                    stderr=out,
                    start_new_session=True,
                )
            pid = self.process.pid
            self.say("tool_start", pid=pid)
            try:
                async with self.patience:
                    await self.process.wait()
            except TimeoutError:
                note = (
                    "[a job now: its result comes later, in a message of its own. "
                    f"Its output: {self.output}. "
                    f"Its process group is {pid}; to stop it: kill -- -{pid}]"
                )
                self.say("job", block=self.answer(Message.text(note)))
                await self.process.wait()
            code = self.process.returncode
            status = f"exit {code if code >= 0 else 128 - code}"
        except (OSError, ValueError, TypeError) as e:  # no such shell; not a command, or a time
            self.output.write_text(f"{e}\n")
        except asyncio.CancelledError:
            status = "killed"
            if self.process:
                await self.kill()
        self.say("block", block=self.answer(*self.printed(status)))


class Context:
    """The file, and what is new: that goes in only as a turn starts, so an edit made
    meanwhile loses none of it. A copy is kept after each turn that does not fail, and
    one that does goes back to it. Once: that uses it up."""

    def __init__(self):
        self.new = []
        for event in history:
            if event["type"] == "message":
                self.new.append(event["message"])
            elif event["type"] == "turn_start" and context.exists():
                self.new = []  # they are in the file
        if self.new:
            self.interrupt(self.new[-1])

    def interrupt(self, message):
        """Answers its calls, which will get no other answer: APIs require one."""
        note = Message.text("[interrupted: its result is not here]")
        if answers := [Call(use).answer(note) for use in Message.uses(message)]:
            self.new.append({"role": "user", "content": answers})

    def take(self) -> list:
        """The messages to send."""
        lines = context.read_bytes().splitlines() if context.exists() else []
        lines += map(dump, self.new)
        self.new = []
        context.write_bytes(b"\n".join([*lines, b""]))
        messages = [json.loads(line) for line in lines]
        for message in messages:
            message["content"] = Message.blocks(message["content"])
            for block in message["content"]:
                if block["type"] == "tool_result":
                    block["content"] = Message.blocks(block["content"])
        return messages

    def keep(self):
        good.write_bytes(context.read_bytes() + b"\n".join([*map(dump, self.new), b""]))

    def go_back(self):
        context.replace(failed)
        good.replace(context)
        self.interrupt(json.loads(context.read_bytes().splitlines()[-1]))


class Agent:
    """Whenever the model is not talking, all that is due goes in as one user message:
    its calls' results, and what waits. A message never waits for a call: one still
    running is answered by a note, and goes on as a job."""

    def __init__(self):
        self.context = Context()
        self.system = system_prompt(context)
        self.sent = []  # what waits to go in: what was typed,
        self.news = []  # and jobs' late results
        self.calls = {}  # the calls of the last turn, by id, in order
        self.jobs = {}  # calls answered by a note, that still run
        self.talking = None  # the model's turn, while it lasts
        self.turns = 0  # of this run
        self.used = 0  # tokens in the context
        self.limit = None  # and how many it holds, if the provider knows
        self.running = self.aborted = self.failed = self.eof = False
        bus.say("hello", session=str(session), provider=PROVIDER, model=MODEL)
        bus.say("system", content=self.system)

    def pending(self) -> list:
        return [call for call in self.calls.values() if not call.result]

    async def talk(self):
        """Worker: the model's turn. Stopped, it keeps the text it had so far, and no calls."""
        said, stop, content, usage, limit = "", "error", [], {}, None
        try:
            provider = importlib.import_module(f"akern.providers.{PROVIDER}")
            request = {
                "model": MODEL,
                "effort": EFFORT,
                "session": str(session),
                "system": self.system,
                "messages": self.context.take(),
                "tools": [shell_tool(SHELL)],
            }
            (dir / "request.json").write_bytes(dump(request))
            async for event in provider.stream(request):
                if event["type"] == "result":
                    stop, content = event["stop"], event["content"]
                    usage, limit = event.get("usage", {}), event.get("limit")
                else:
                    said += event.get("text", "")
                    bus.say(**event)
        except asyncio.CancelledError:
            stop, content = "aborted", [Message.text(said)] if said else []
        except Exception as e:
            why = str(e) if isinstance(e, providers.ProviderError) else repr(e)
            bus.say("error", where="provider", message=why)
            if good.exists():
                self.context.go_back()
                note = f"The context is back to before it; what failed is in {failed}"
                bus.say("send", content=f"[your next turn failed: {why}. {note}]")
        if stop != "tool_use":
            content = [b for b in content if b["type"] != "tool_use"]
        if content:
            bus.say("message", message={"role": "assistant", "content": content})
        bus.say("turn_end", stop=stop, usage=usage, limit=limit)

    def go_on(self):
        if pending := self.pending():
            if (self.sent or self.news) and not self.aborted:
                for call in pending:
                    call.hurry()
            return
        if not self.running and (self.sent or self.news):
            self.running, self.aborted, self.turns = True, False, 0
            bus.say("run_start")
        due = [call.result for call in self.calls.values()]
        self.calls = {}
        if due and self.used:
            of = f" of {self.limit}" if self.limit else ""
            due[-1]["content"].append(Message.text(f"[context: {self.used}{of} tokens]"))
        if not self.aborted:
            due += self.sent + self.news
            self.sent, self.news = [], []
        if due:
            message = {"role": "user", "content": due}
            self.context.new.append(message)
            bus.say("message", message=message)
        if due and not self.aborted:
            self.turns += 1
            bus.say("turn_start", turn=self.turns)
            # at once: stopped right away, it still says its last
            self.talking = bus.workers.create_task(self.talk(), eager_start=True)
        elif self.running:
            self.failed = self.failed and not self.aborted
            reason = "aborted" if self.aborted else "error" if self.failed else "done"
            bus.say("run_end", reason=reason)
            self.running = self.aborted = False  # and if more is due, hearing that goes on
        elif self.eof and not self.jobs:
            bus.say("exit")

    async def hear(self, event):
        """Hears an event; then goes on, if there is anything to go on with."""
        match event:
            case {"type": "send", "content": content}:
                self.sent += Message.blocks(content)
                if event.get("when") == "now" and self.talking:
                    self.talking.cancel()
            case {"type": "abort"}:
                self.aborted = True
                self.sent = []
                for call in self.pending():
                    call.task.cancel()
                if event.get("jobs"):
                    for call in self.jobs.values():
                        call.task.cancel()
                    self.jobs = {}  # their results are not news
                if self.talking:
                    self.talking.cancel()
            case {"type": "message", "message": {"role": "assistant"} as message}:
                self.context.new.append(message)
                for use in Message.uses(message):
                    call = self.calls[use["id"]] = Call(use)
                    call.task = bus.workers.create_task(call.live(), eager_start=True)
                    if self.aborted:  # asked for before it was stopped
                        call.task.cancel()
            case {"type": "turn_end", "stop": stop, "usage": usage}:
                self.talking, self.failed = None, stop == "error"
                self.used = sum(usage.values()) or self.used
                self.limit = event["limit"] or self.limit
                if not self.failed:
                    self.context.keep()
            case {"type": "job", "call": id, "block": note}:
                self.jobs[id] = self.calls[id]
                self.calls[id].result = note
            case {"type": "block", "call": id, "block": result}:
                if id in self.jobs:
                    del self.jobs[id]
                    first = result["content"][0]
                    first["text"] = f"[the job {id} has ended] {first['text']}"
                    self.news += result["content"]
                elif id in self.calls:
                    self.calls[id].result = result
            case {"type": "eof"}:
                self.eof = True
        if not self.talking:
            self.go_on()
