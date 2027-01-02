"""The public event boundary. No terminal, wire encoding, or provider imports here."""

import asyncio
import tempfile
from pathlib import Path
from uuid import uuid4

from . import agent


def session_path(name=None):
    if name:
        return Path(name).absolute()
    with tempfile.NamedTemporaryFile(prefix="akern-session-", delete=False) as f:
        return Path(f.name)


def validate(command):
    """Return a normalized copy. Never enqueue arbitrary agent-internal events."""
    if not isinstance(command, dict):
        raise ValueError("expected an object")
    match command:
        case {"type": "send", "content": content}:
            if isinstance(content, list):
                for block in content:
                    match block:
                        case {"type": "text" | "input_text", "text": str()}:
                            pass
                        case {"type": "input_image", "image_url": str()}:
                            pass
                        case {"type": "image", "source": {"type": "url", "url": str()}}:
                            pass
                        case {"type": "image", "source": {"type": "base64", "media_type": str(), "data": str()}}:
                            pass
                        case _:
                            raise ValueError("invalid content block")
            if not isinstance(content, (str, list)) or not content:
                raise ValueError("expected nonempty content")
            ident = command.get("id", str(uuid4()))
            if not isinstance(ident, str) or not ident:
                raise ValueError("expected a nonempty string id")
            if command.get("when") not in (None, "now"):
                raise ValueError("when must be now or omitted")
            result = dict(type="send", id=ident, content=content)
            if command.get("when"):
                result["when"] = "now"
            return result
        case {"type": "abort"}:
            if not isinstance(command.get("jobs", False), bool):
                raise ValueError("jobs must be boolean")
            return dict(type="abort", jobs=command.get("jobs", False))
        case {"type": "cancel", "call": str(call)}:
            return dict(type="cancel", call=call)
        case {"type": "exit" | "eof" as kind}:
            return dict(type=kind)
    raise ValueError("expected send, abort, cancel, eof or exit")


def public(event):
    """Keep context snapshots, reasoning, system prompts and cache keys private."""
    kind = event["type"]
    if kind == "hello":
        return dict(type="hello", session=event["session"], model=event["model"], version=1)
    if kind in {
        "send", "accepted", "rejected", "run_start", "turn_start", "turn_end", "run_end",
        "text_delta", "thinking", "tool_start", "block", "job", "error", "retry", "exit",
    }:
        return event.copy()


class _Finished(Exception):
    pass


class Agent:
    """One in-process conversation. Submit commands on the event loop running serve."""

    def __init__(self, path, cwd=None, *, model=None, repair=None):
        self.model = agent.MODEL if model is None else model
        self.effort = agent.EFFORT
        self.repair = repair
        self._session = None
        self.path = Path(path).absolute()
        self.cwd = cwd or Path.cwd()
        self._incoming = asyncio.Queue()
        self._closed = False

    def set_model(self, model):
        """Change the model for subsequent turns, including shell subagents."""
        self.model = model
        if self._session is not None:
            self._session.model = model

    def set_effort(self, effort):
        """Change the reasoning effort for subsequent turns. Empty is the provider's default."""
        self.effort = effort
        if self._session is not None:
            self._session.effort = effort

    @property
    def closed(self):
        return self._closed

    def submit(self, command):
        item = validate(command)
        if self._closed and item["type"] not in ("exit", "abort"):
            raise ValueError("input closed")
        self._incoming.put_nowait(item)
        if item["type"] in ("eof", "exit"):
            self._closed = True
        return item.get("id")

    def history(self):
        if self.path.exists():
            with self.path.open("rb") as f:
                for event in agent.Session(f, self.cwd).history:
                    if item := public(event):
                        yield item

    async def serve(self, emit):
        """Publish dicts in log order to a synchronous callback. Return the exit code."""
        failed = False
        with self.path.open("ab", buffering=0) as log:
            session = self._session = agent.Session(log, self.cwd)
            session.model = self.model
            session.effort = self.effort
            session.repair = self.repair

            async def receive():
                while True:
                    session.events.put_nowait(await self._incoming.get())

            try:
                async with asyncio.TaskGroup() as workers:
                    workers.create_task(receive())
                    async for event in agent.run(session, workers):
                        if item := public(event):
                            emit(item)
                        if event["type"] == "run_end":
                            failed = event["reason"] == "error"
                    # Also cancel the input pump and outstanding shell jobs on immediate exit.
                    raise _Finished
            except* _Finished:
                pass
        return int(failed)
