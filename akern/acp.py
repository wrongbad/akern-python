"""ACP v2 preview over stdio. This agent executes shell commands without approval."""

import argparse
import asyncio
import json
import os
import re
import sys
from pathlib import Path
from uuid import UUID, uuid4, uuid5

from .interface import Agent
from .stdio import json_line, read_lines


class Failure(Exception):
    def __init__(self, code, message):
        self.error = dict(code=code, message=message)


def text(value):
    return dict(type="text", text=value)


def prompt_text(parts):
    if not isinstance(parts, list) or not parts:
        raise ValueError("expected prompt blocks")
    result = []
    for part in parts:
        match part:
            case {"type": "text", "text": str(value)}:
                result.append(value)
            case {"type": "resource_link", "name": str(name), "uri": str(uri)}:
                result.append(f"[{name}]({uri})")
            case _:
                raise ValueError("expected text or resource_link")
    return "\n".join(result)


class Conversation:
    """Translate the public event stream into ACP updates, including replay."""

    def __init__(self, server, sid, cwd):
        self.server = server
        self.sid = sid
        self.cwd = cwd
        self.core = Agent(server.root / sid / "events", cwd)
        self.pending = {}
        self.inserted = set()
        self.inputs = {}
        self.jobs = set()
        self.tools = set()
        self.running = False
        self.reason = None
        self.error = None
        self.message = None
        self.index = 0
        self.task = None

    def update(self, update_kind, **data):
        params = dict(sessionId=self.sid, update=dict(sessionUpdate=update_kind, **data))
        self.server.write(dict(jsonrpc="2.0", method="session/update", params=params))

    def state(self, reason=None):
        args = dict(state="running" if self.running else "idle",
                    background=[dict(type="tool_call", toolCallId=i) for i in sorted(self.jobs)])
        if reason:
            args["stopReason"] = reason
            if reason == "error" and self.error:
                args["error"] = dict(code=-32603, message=self.error)
        self.update("state_update", **args)

    def prompt(self, request, params):
        key = params.get("idempotencyKey")
        if key is not None and (not isinstance(key, str) or not 1 <= len(key) <= 255):
            raise ValueError("invalid idempotencyKey")
        ident = str(uuid5(UUID(self.sid), key)) if key else str(uuid4())
        if ident in self.inserted:
            self.server.reply(request, dict(messageId=ident))
        elif ident in self.pending:
            self.pending[ident].append(request)
        else:
            content = prompt_text(params.get("prompt"))
            self.core.submit(dict(type="send", id=ident, content=content))
            self.pending[ident] = [request]

    def reject(self, ident):
        for request in self.pending.pop(ident, []):
            self.server.error(request, -32800, "Prompt cancelled before insertion")
        self.inputs.pop(ident, None)

    def emit(self, event):
        self.index += 1
        match event:
            case {"type": "send", "id": ident, "content": content}:
                self.inputs[ident] = content
            case {"type": "accepted", "id": ident}:
                self.inserted.add(ident)
                self.update("user_message", messageId=ident, content=[text(self.inputs.pop(ident))])
                for request in self.pending.pop(ident, []):
                    self.server.reply(request, dict(messageId=ident))
            case {"type": "rejected", "id": ident}:
                self.reject(ident)
            case {"type": "run_start"}:
                self.running = True
                self.error = self.reason = None
                self.state()
            case {"type": "turn_start"}:
                self.message = None
            case {"type": "text_delta", "text": value}:
                if self.message is None:
                    self.message = f"agent-{self.index}"
                self.update("agent_message_chunk", messageId=self.message, content=text(value))
            case {"type": "tool_start", "call": call, "input": args}:
                self.tools.add(call)
                self.update("tool_call_update", toolCallId=call, name="shell", kind="execute",
                            status="in_progress", title=args["command"], rawInput=args)
            case {"type": "job", "call": call}:
                self.jobs.add(call)
                self.state()
            case {"type": "block", "call": call, "block": block}:
                self.tools.discard(call)
                output = block["output"][0]["text"]
                status = "completed" if output.startswith("[exit 0]") else "failed"
                if output.startswith("[killed]"):
                    status = "cancelled"
                self.update("tool_call_update", toolCallId=call, status=status,
                            content=[dict(type="content", content=text(output))])
                if call in self.jobs:
                    self.jobs.remove(call)
                    self.state()
            case {"type": "error", "message": message}:
                self.error = message
            case {"type": "turn_end", "stop": stop}:
                self.reason = stop if stop in ("max_tokens", "refusal") else "end_turn"
            case {"type": "run_end", "reason": reason}:
                self.running = False
                self.state({"aborted": "cancelled", "error": "error"}.get(reason, self.reason))

    def finish(self, reason="cancelled"):
        for ident in list(self.pending):
            self.reject(ident)
        for call in self.tools:
            self.update("tool_call_update", toolCallId=call, status="cancelled")
        self.tools.clear()
        if self.running or self.jobs:
            self.jobs.clear()
            self.running = False
            self.state(reason)

    async def drive(self):
        try:
            await self.core.serve(self.emit)
        except Exception as exc:
            self.error = str(exc)
            self.finish("error")
            print(f"akern-acp: {exc}", file=sys.stderr)
        finally:
            self.finish()

    async def close(self):
        self.core.submit(dict(type="exit"))
        await self.task


def directory(value):
    if not isinstance(value, str) or not Path(value).is_absolute() or not Path(value).is_dir():
        raise ValueError("cwd must be an existing absolute directory")
    return Path(value).resolve()


class Server:
    def __init__(self, root, write=json_line):
        self.root = root
        self.write = write
        self.sessions = {}
        self.initialized = False

    def reply(self, request, result):
        self.write(dict(jsonrpc="2.0", id=request, result=result))

    def error(self, request, code, message):
        self.write(dict(jsonrpc="2.0", id=request, error=dict(code=code, message=message)))

    def listing(self, params):
        cwd = directory(params["cwd"]) if params.get("cwd") is not None else None
        if params.get("cursor") is not None:
            raise ValueError("unknown cursor")
        rows = []
        for file in sorted(self.root.glob("*/cwd")):
            if not re.fullmatch("[0-9a-f]{32}", file.parent.name):
                continue
            saved = file.read_text()
            if cwd is None or str(cwd) == saved:
                rows.append(dict(sessionId=file.parent.name, cwd=saved))
        return dict(sessions=rows)

    def open(self, params, new):
        cwd = directory(params.get("cwd"))
        if any(params.get(k) for k in ("additionalDirectories", "mcpServers", "systemPrompt", "configOptions")):
            raise ValueError("unsupported session options")
        cursor = params.get("replayFrom")
        if cursor is not None and (new or cursor != {"type": "start"}):
            raise ValueError("unsupported replay cursor")
        sid = uuid4().hex if new else params.get("sessionId")
        if not isinstance(sid, str) or not re.fullmatch("[0-9a-f]{32}", sid):
            raise Failure(-32002, "Unknown session")
        folder = self.root / sid
        if new:
            folder.mkdir(parents=True, mode=0o700)
            (folder / "cwd").write_text(str(cwd))
        elif not (folder / "cwd").is_file() or (folder / "cwd").read_text() != str(cwd):
            raise Failure(-32002, "Unknown session for this directory")
        current = self.sessions.get(sid)
        if not current or cursor:
            view = Conversation(self, sid, cwd)
            for event in view.core.history():
                if cursor:
                    view.emit(event)
                else:
                    view.index += 1
                    if event["type"] == "accepted":
                        view.inserted.add(event["id"])
            if not current:
                view.finish()
                self.sessions[sid] = view
                view.task = asyncio.create_task(view.drive())
            if cursor:
                view.update("replay_complete")
        return dict(sessionId=sid) if new else {}

    async def dispatch(self, method, params, request):
        if method == "initialize":
            version = params.get("protocolVersion")
            info = params.get("info")
            if (type(version) is not int or not 0 <= version <= 65535
                    or not isinstance(info, dict)
                    or not all(isinstance(info.get(k), str) for k in ("name", "version"))):
                raise ValueError("expected protocolVersion and info")
            if version < 2:
                raise Failure(-32022, "akern-acp requires ACP v2")
            self.initialized = True
            return dict(protocolVersion=2, info=dict(name="akern", version="0.1.0"),
                        capabilities=dict(session={}))
        if not self.initialized:
            raise Failure(-32002, "Initialize first")
        if method == "session/list":
            return self.listing(params)
        if method in ("session/new", "session/resume"):
            return self.open(params, method == "session/new")
        if method not in ("session/prompt", "session/cancel", "session/close"):
            raise Failure(-32601, "Method not found")
        sid = params.get("sessionId")
        if not isinstance(sid, str):
            raise ValueError("expected sessionId")
        current = self.sessions.get(sid)
        if method == "session/close":
            if current:
                await current.close()
                del self.sessions[sid]
            return {}
        if not current or current.task.done():
            raise Failure(-32002, "Inactive session")
        if method == "session/cancel":
            current.core.submit(dict(type="abort"))
            return {}
        current.prompt(request, params)
        return None  # Acknowledge on insertion, never on queueing.

    async def handle(self, line):
        try:
            obj = json.loads(line)
        except ValueError:
            self.error(None, -32700, "Parse error")
            return
        if not isinstance(obj, dict) or obj.get("jsonrpc") != "2.0" or not isinstance(obj.get("method"), str):
            self.error(None, -32600, "Invalid request")
            return
        request = obj.get("id")
        if "id" not in obj and obj["method"] != "session/cancel":
            return
        if "id" in obj and type(request) not in (int, str):
            self.error(None, -32600, "Invalid request ID")
            return
        try:
            params = obj.get("params", {})
            if not isinstance(params, dict):
                raise ValueError("expected object params")
            result = await self.dispatch(obj["method"], params, request)
            if request is not None and result is not None:
                self.reply(request, result)
        except Failure as exc:
            if request is not None:
                self.error(request, **exc.error)
        except (ValueError, OSError) as exc:
            if request is not None:
                self.error(request, -32602, str(exc))

    async def serve(self):
        lines = asyncio.Queue()
        read_lines(lines.put_nowait)
        try:
            while (line := await lines.get()) is not None:
                await self.handle(line)
                await asyncio.sleep(0)
        finally:
            await asyncio.gather(*(s.close() for s in self.sessions.values()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    home = Path(os.environ.get("XDG_STATE_HOME") or Path.home() / ".local/state")
    asyncio.run(Server(home / "akern/acp").serve())


if __name__ == "__main__":
    main()
