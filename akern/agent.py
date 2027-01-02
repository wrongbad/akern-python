"""The keyboard, model and commands all write to one queue. run() logs and
yields each event, and decides when to start the next turn.

    S                           every event, one per line: resuming is reading it again
    S.d/context.jsonl           what the model is sent, one Responses item per line: its to edit
    S.d/context.jsonl.ok        the same, after the last turn that did not fail
    S.d/context.jsonl.failed    the last one whose turn did
    S.d/request.json            the last request
    S.d/calls/ID.out            all that a call printed
"""

import asyncio
import base64
import json
import os
import re
import signal
from contextlib import suppress
from pathlib import Path
from uuid import uuid4

from . import responses
from .prompt import shell_tool, system_prompt

MODEL = os.environ.get("AKERN_MODEL", "")
EFFORT = os.environ.get("AKERN_EFFORT", "")
SHELL = os.environ.get("AKERN_SHELL") or "bash"
HUGE = 10_000_000  # bytes of output: more than any context holds, so it is not even read
IMAGES = {  # by how they begin
    "image/png": rb"\x89PNG\r\n\x1a\n",
    "image/jpeg": rb"\xff\xd8\xff",
    "image/gif": rb"GIF8[79]a",
    "image/webp": rb"(?s)RIFF....WEBP",
}


def dump(value) -> bytes:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":")).encode(errors="replace")


class Session:
    def __init__(self, log, cwd=None):
        self.cwd = cwd or Path.cwd()
        self.model = MODEL
        self.effort = EFFORT
        self.repair = None
        self.log = log
        self.events = asyncio.Queue()
        self.path = Path(log.name)
        self.dir = Path(f"{self.path}.d")
        (self.dir / "calls").mkdir(parents=True, exist_ok=True)
        self.history = []
        self.cache_key = str(uuid4())
        for line in self.path.read_bytes().split(b"\n"):
            with suppress(ValueError):  # half a line, from a crash
                event = json.loads(line)
                self.history.append(event)
                if event.get("type") == "hello" and event.get("prompt_cache_key"):
                    self.cache_key = event["prompt_cache_key"]

    def append(self, event):
        self.log.write(dump(event) + b"\n")
        return event

    def say(self, type, **fields):
        self.events.put_nowait({"type": type, **fields})


def text(value) -> dict:
    return {"type": "input_text", "text": value}


def blocks(content) -> list:
    """A hand-edited message may contain a plain string instead of a list of blocks."""
    return [text(content)] if isinstance(content, str) else content


def shell_arguments(use):
    if use["name"] != "shell":
        raise ValueError(f"no tool named {use['name']}")
    args = use["input"]
    command = args.get("command")
    if not isinstance(command, str) or not command:
        raise ValueError("no command given")
    wait = args.get("wait")
    if wait is not None and (type(wait) not in (int, float) or wait < 0):
        raise ValueError("wait must be a nonnegative number")
    return command, wait


def tool_result(call_id, *content):
    return {"type": "function_call_output", "call_id": call_id, "output": list(content)}


def part(block):
    if block["type"] == "text":
        return text(block["text"])
    if block["type"] == "image":
        src = block["source"]
        url = (
            src["url"] if src["type"] == "url" else f"data:{src['media_type']};base64,{src['data']}"
        )
        return {"type": "input_image", "image_url": url}
    return block


def items(message):
    """Read older block-based sessions without changing their files or discarding signatures."""
    if "type" in message:
        return [message]
    content = blocks(message["content"])
    if message["role"] == "user":
        results = [
            tool_result(b["tool_use_id"], *map(part, blocks(b["content"])))
            for b in content
            if b["type"] == "tool_result"
        ]
        parts = [part(b) for b in content if b["type"] != "tool_result"]
        if parts:
            results.append({"type": "message", "role": "user", "content": parts})
        return results
    if message["role"] != "assistant":
        return [{"type": "message", **message}]
    out = []
    if message.get("openai"):
        out.append({"type": "reasoning", "summary": [], "chat_reasoning": message["openai"]})
    for b in content:
        match b["type"]:
            case "tool_use":
                out.append(
                    {
                        "type": "function_call",
                        "name": b["name"],
                        "call_id": b["id"],
                        "arguments": json.dumps(b["input"]),
                    }
                )
            case "thinking" | "redacted_thinking":
                out.append({"type": "reasoning", "summary": [], "anthropic_thinking": b})
            case _:
                out.append({"type": "message", "role": "assistant", "content": b["text"]})
    return out


def read_items(data):
    return [item for line in data.splitlines() for item in items(json.loads(line))]


class Call:
    """A command, in a session of its own: killing it kills all it started, and it has no
    terminal, where asking for a password would wait for good."""

    def __init__(self, session, use):
        self.session = session
        self.id = use["call_id"]
        try:
            args = json.loads(use["arguments"])
        except (ValueError, TypeError):
            args = {}
        self.use = {"name": use["name"], "input": args if isinstance(args, dict) else {}}
        name = re.sub(r"[^A-Za-z0-9_-]", "_", self.id)  # an id comes from a model
        self.output = session.dir / "calls" / f"{name}.out"
        self.process = None
        self.timer = None

    def say(self, type, **fields):
        if self.process is not None:
            fields["pid"] = self.process.pid
        self.session.say(type, call=self, name=self.use["name"], input=self.use["input"], **fields)

    def printed(self, status) -> list:
        """What it printed, as the model sees it: text, all of it, or an image; anything
        else is only named."""
        if (size := self.output.stat().st_size) > HUGE:
            return [text(f"[{status}]\n[{size} bytes, not shown. It is in {self.output}]")]
        data = self.output.read_bytes()
        for kind, magic in IMAGES.items():
            if re.match(magic, data):
                encoded = base64.b64encode(data).decode()
                note = text(f"[{status}]\n[{kind}, {len(data)} bytes]")
                return [note, {"type": "input_image", "image_url": f"data:{kind};base64,{encoded}"}]
        shown = data.decode(errors="replace")
        if "\0" in shown or shown.count("\ufffd") * 8 > len(shown):  # a stray byte is still text
            shown = f"[{len(data)} bytes, not text, not shown. It is in {self.output}]"
        return [text(f"[{status}]\n{shown}")]

    async def launch(self, command):
        with self.output.open("wb") as out:
            self.process = await asyncio.create_subprocess_exec(
                SHELL,
                "-c",
                command,
                stdin=asyncio.subprocess.DEVNULL,
                stdout=out,
                stderr=out,
                start_new_session=True,
                cwd=self.session.cwd,
                env={**os.environ, "AKERN_MODEL": self.session.model},
            )
        self.say("tool_start")

    async def run(self, aborted):
        try:
            if aborted:
                self.output.write_bytes(b"")
                return self.result("killed")
            command, wait = shell_arguments(self.use)
            await self.launch(command)
            if wait is not None:
                self.timer = asyncio.get_running_loop().call_later(wait, self.say, "deadline")
        except (OSError, ValueError, TypeError) as e:
            self.output.write_text(f"{e}\n")
            return self.result("not run")

        try:
            code = await self.process.wait()
            status = f"exit {code if code >= 0 else 128 - code}"
        except asyncio.CancelledError:
            with suppress(ProcessLookupError, PermissionError):
                os.killpg(self.process.pid, signal.SIGKILL)
            await self.process.wait()
            status = "killed"
        finally:
            if self.timer:
                self.timer.cancel()
        self.result(status)

    def result(self, status):
        result = tool_result(self.id, *self.printed(status))
        self.say("block", block=result, output=str(self.output))

    def background_notice(self):
        if self.timer:
            self.timer.cancel()
        note = (
            "[A job now: its result comes later, in a message of its own. "
            f"Output file: {self.output}. Process group: {self.process.pid}.]"
        )
        result = tool_result(self.id, text(note))
        self.say("job", block=result)
        return result

    def job_result(self, block):
        first, *rest = block["output"]
        return [text(f"[the job {self.id} has ended] {first['text']}"), *rest]


def meter(turn_end) -> str:
    """How full it is, if the provider said."""
    used, limit = sum((turn_end.get("usage") or {}).values()), turn_end.get("limit")
    return f"context: {used}{f' of {limit}' if limit else ''} tokens" if used else ""


class Context:
    """The file, and what is new: that goes in only as a turn starts, so an edit made
    meanwhile loses none of it. A copy is kept after each turn that does not fail, and
    one that does goes back to it. Once: that uses it up."""

    def __init__(self, session):
        self.session = session
        self.file = session.dir / "context.jsonl"
        self.system = system_prompt(self.file, session.cwd)
        self.good = session.dir / "context.jsonl.ok"
        self.failed = session.dir / "context.jsonl.failed"
        self.pending = []
        self.meter = ""
        has_context = self.file.exists()
        jobs, lost = set(), set()  # lost: a restart ended them, and no turn has said so since
        for event in session.history:
            match event["type"]:
                case "job":
                    jobs.add(event["call"])
                case "block":
                    jobs.discard(event["call"])
                case "hello":
                    lost |= jobs
                    jobs = set()
                case "turn_start":
                    lost = set()
            if event["type"] == "message":
                self.pending.extend(items(event["message"]))
            elif event["type"] == "turn_end":
                self.meter = meter(event) or self.meter
            elif event["type"] == "turn_start" and has_context:
                self.pending = []  # they are in the file
        self.interrupt(self.pending)
        lost |= jobs
        if lost:
            notes = [text(f"[the job {i} was interrupted: no result will come]") for i in sorted(lost)]
            self.pending.append({"type": "message", "role": "user", "content": notes})

    def interrupt(self, history):
        """Supply missing results after a restart or a rollback, without running calls."""
        owed = {}
        for item in history:
            if item["type"] == "function_call":
                owed[item["call_id"]] = None
            elif item["type"] == "function_call_output":
                owed.pop(item["call_id"], None)
        for call_id in owed:
            self.pending.append(tool_result(call_id, text("[interrupted: its result is not here]")))

    def snapshot(self) -> bytes:
        """Combine the file as edited with messages received since the last turn."""
        lines = self.file.read_bytes().splitlines() if self.file.exists() else []
        lines.extend(map(dump, self.pending))
        return b"\n".join([*lines, b""])

    def load(self) -> list:
        data = self.snapshot()
        self.file.write_bytes(data)
        self.pending = []
        return read_items(data)

    def record(self, message):
        self.pending.append(message)
        self.session.say("message", message=message)

    def user(self, results, content):
        """The context meter goes on the last tool result, or before plain input."""
        if self.meter:
            note = text(f"[{self.meter}]")
            if results:
                results[-1]["output"].append(note)
            else:
                content.insert(0, note)
        for result in results:
            self.record(result)
        if content:
            self.record({"type": "message", "role": "user", "content": list(map(part, content))})

    def request(self):
        request = {
            "model": self.session.model,
            **({"reasoning": {"effort": self.session.effort}} if self.session.effort else {}),
            "instructions": self.system,
            "prompt_cache_key": self.session.cache_key,
            "input": self.load(),
            "store": False,
            "stream": True,
            "include": ["reasoning.encrypted_content"],
            "tools": [shell_tool(SHELL)],
        }
        (self.session.dir / "request.json").write_bytes(dump(request))
        return request

    def recover(self, error):
        why = str(error) if isinstance(error, responses.ProviderError) else repr(error)
        self.session.say("error", where="provider", message=why)
        if not self.good.exists():
            return
        self.file.replace(self.failed)
        self.good.replace(self.file)
        self.interrupt(read_items(self.file.read_bytes()))
        note = f"The context is back to before it; what failed is in {self.failed}"
        self.session.say("send", content=f"[your next turn failed: {why}. {note}]")

    async def turn(self):
        """Checkpoint the reply before the requested commands can edit the context."""
        try:
            request = self.request()
            while True:
                try:
                    output, end = await responses.respond(request, self.session.say)
                    break
                except responses.ProviderError as error:
                    if not self.session.repair:
                        raise
                    try:
                        model = await self.session.repair(error)
                    except asyncio.CancelledError:
                        self.session.say("turn_end", stop="aborted", usage={}, limit=None)
                        return []
                    if model is False:
                        # Explicit cancellation must not trigger automatic context recovery.
                        self.session.say("turn_end", stop="aborted", usage={}, limit=None)
                        return []
                    if not model:
                        raise
                    self.session.model = request["model"] = model
                    (self.session.dir / "request.json").write_bytes(dump(request))

            calls = [item for item in output if item["type"] == "function_call"]
            if any(
                not all(
                    isinstance(c.get(k), str) and c[k] for k in ("call_id", "name", "arguments")
                )
                for c in calls
            ) or len({c["call_id"] for c in calls}) != len(calls):
                raise ValueError("invalid or duplicate function call")
        except Exception as error:  # noqa: BLE001 - a bad context or provider can fail in many ways
            self.recover(error)
            self.session.say("turn_end", stop="error", usage={}, limit=None)
            return []

        for item in output:
            self.record(item)
        self.session.say("turn_end", **end)
        self.meter = meter(end) or self.meter
        if end["stop"] == "error":
            return []
        self.good.write_bytes(self.snapshot())
        return calls


async def run(session, workers):
    context = Context(session)
    session.say("hello", session=str(session.path), model=session.model, prompt_cache_key=session.cache_key)
    session.say("system", content=context.system)

    model_task = None
    calls = {}  # This turn's calls in order, each awaiting one answer.
    jobs = set()  # Already answered with a background notice.
    messages, news, submissions = [], [], []
    turn = 0
    aborted = failed = eof = False

    while True:
        event = await session.events.get()
        source = event.get("call")
        if isinstance(source, Call):
            event["call"] = source.id  # Only the ID belongs in the transcript.
        yield session.append(event)

        match event:
            case {"type": "exit"}:
                return
            case {"type": "eof"}:
                eof = True
            case {"type": "send", "content": content}:
                messages.extend(blocks(content))
                if "id" in event:
                    submissions.append(event["id"])
                if event.get("when") == "now" and model_task:
                    model_task.cancel()
            case {"type": "abort"}:
                aborted = turn > 0
                messages.clear()
                for ident in submissions:
                    yield session.append(dict(type="rejected", id=ident, reason="aborted"))
                submissions.clear()
                if model_task:
                    model_task.cancel()
                if event.get("jobs"):
                    for job in jobs:
                        job.task.cancel()
                    jobs.clear()
            case {"type": "cancel", "call": ident}:  # One command. The turn goes on without it.
                for call in [*calls, *jobs]:
                    if call.id == ident and call.process and not call.task.cancelling():
                        call.task.cancel()
                continue
            case {"type": "turn_end", "stop": stop}:
                failed = stop == "error"
                for use in model_task.result():
                    call = Call(session, use)
                    calls[call] = None
                    call.task = workers.create_task(call.run(aborted), eager_start=True)
                model_task = None
            case {"type": "block", "block": block}:
                if source in jobs:
                    jobs.remove(source)
                    news.extend(source.job_result(block))
                elif source in calls and calls[source] is None:
                    calls[source] = block
            case {"type": "tool_start" | "deadline"}:
                pass  # Reconsider the wait now that we have a PID or a deadline expired.
            case _:
                continue

        if model_task:
            continue

        # A deadline closes one call. New input closes every call with a PID.
        for call, answer in calls.items():
            if answer is not None or not call.process:
                continue
            if aborted:
                if not call.task.cancelling():
                    call.task.cancel()
            elif messages or news or (event["type"] == "deadline" and source is call):
                calls[call] = call.background_notice()
                jobs.add(call)
        if None in calls.values():
            continue

        results = list(calls.values())
        calls.clear()
        if aborted:
            if results:
                context.user(results, [])
                results = []
            session.say("run_end", reason="aborted")
            turn = 0
            aborted = False

        if results or messages or news:
            if turn == 0:
                session.say("run_start")
            turn += 1
            context.user(results, messages + news)
            for ident in submissions:
                yield session.append(dict(type="accepted", id=ident))
            submissions.clear()
            messages.clear()
            news.clear()
            session.say("turn_start", turn=turn)
            model_task = workers.create_task(context.turn(), eager_start=True)
            continue

        if turn > 0:
            session.say("run_end", reason="error" if failed else "done")
            turn = 0
        if eof and not jobs:
            session.say("exit")
