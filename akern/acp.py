"""ACP v1 and v2 preview over stdio. This agent executes shell commands without approval."""

import argparse
import asyncio
import json
import os
import re
import shutil
import sys
from pathlib import Path
from uuid import UUID, uuid4, uuid5

from .interface import Agent
from .stdio import json_line, read_lines
from .tui_setup import default_model, remember

LOOKUP = 10  # seconds a request waits for the model list, which can arrive later
EFFORTS = "low", "medium", "high"


class Failure(Exception):
    def __init__(self, code, message):
        self.error = dict(code=code, message=message)


def text(value):
    return dict(type="text", text=value)


async def available_models(partial):
    """What the signed-in providers offer, or what the endpoint at AKERN_BASE_URL lists.

    Until all of them answer, partial holds what the first ones offer.
    """
    if os.environ.get("AKERN_BASE_URL"):
        from .http import models

        names, states = await models()
    else:
        from akern_proxy.models import catalog

        found = await catalog(partial)
        names = [row["id"] for row in found["data"]]
        states = {row["name"]: row["status"] for row in found["connections"]}
    for name, state in states.items():
        # Signed out is normal for one connection while another works.
        if state not in ("ready", "not signed in") or state != "ready" and not names:
            print(f"akern-acp: {name}: {state}", file=sys.stderr)
    return names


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
        self.core = Agent(server.root / sid / "events", cwd, model=self.saved_model())
        file = server.root / sid / "effort"
        if file.is_file():
            self.core.set_effort(file.read_text())
        self.pending = {}
        self.inserted = set()
        self.inputs = {}
        self.jobs = set()
        self.tools = {}
        self.running = False
        self.reason = None
        self.error = None
        self.message = None
        self.index = 0
        self.task = None

    def update(self, update_kind, **data):
        params = dict(sessionId=self.sid, update=dict(sessionUpdate=update_kind, **data))
        self.server.write(dict(jsonrpc="2.0", method="session/update", params=params))

    def saved_model(self):
        """What was picked in this session, else the preferred model, else the first listed."""
        file = self.server.root / self.sid / "model"
        picked = file.read_text() if file.is_file() else default_model()
        return picked or next(iter(self.server.models), "")

    def pick(self, model):
        self.core.set_model(model)
        (self.server.root / self.sid / "model").write_text(model)
        try:
            remember(model)  # New sessions start with it, as in akern-tui.
        except OSError as exc:
            print(f"akern-acp: could not save the preferred model: {exc}", file=sys.stderr)

    def pick_effort(self, effort):
        self.core.set_effort(effort)
        (self.server.root / self.sid / "effort").write_text(effort)

    def efforts(self):
        """The levels every provider takes, and the one in use. Empty is the provider's default."""
        return list(dict.fromkeys(["", *EFFORTS, self.core.effort]))

    def options(self):
        """The model and effort selectors. Without a model there is nothing to choose yet."""
        current, names = self.core.model, self.server.models
        if not current:
            return []
        if current not in names:
            names = [current, *names]
        ident = "id" if self.server.version == 1 else "configId"
        choices = [dict(value=name, name=name) for name in names]
        levels = [dict(value=level or "default", name=level or "Default") for level in self.efforts()]
        return [{ident: "model", "name": "Model", "category": "model", "type": "select",
                 "currentValue": current, "options": choices},
                {ident: "effort", "name": "Thinking effort", "category": "thought_level",
                 "type": "select", "currentValue": self.core.effort or "default", "options": levels}]

    def models_changed(self):
        if not self.core.model and self.server.models:
            self.core.set_model(self.server.models[0])
        self.update("config_option_update", configOptions=self.options())

    def state(self, reason=None):
        args = dict(state="running" if self.running else "idle",
                    background=[dict(type="tool_call", toolCallId=i) for i in sorted(self.jobs)])
        if reason:
            args["stopReason"] = reason
            if reason == "error" and self.error:
                args["error"] = dict(code=-32603, message=self.error)
        self.update("state_update", **args)

    def running_tool(self, call):
        args = self.tools[call]
        self.update("tool_call_update", toolCallId=call, name="shell", kind="execute",
                    status="in_progress", title=args["command"], rawInput=args,
                    capabilities=dict(cancel={}))

    def synchronize(self):
        """Every v2 resume ends with the current state, after the jobs it lists."""
        for call in sorted(self.jobs):
            self.running_tool(call)
        self.state()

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
                self.tools[call] = args
                self.running_tool(call)
            case {"type": "job", "call": call}:
                self.jobs.add(call)
                self.state()
            case {"type": "block", "call": call, "block": block}:
                self.tools.pop(call, None)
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


class ConversationV1(Conversation):
    """ACP 1 keeps a prompt request open until foreground work finishes."""

    active_request = None

    def prompt(self, request, params):
        if self.pending or self.active_request is not None:
            raise Failure(-32600, "A prompt is already running in this session")
        content = prompt_text(params.get("prompt"))
        ident = self.core.submit(dict(type="send", content=content))
        self.pending[ident] = [request]

    def reject(self, ident):
        for request in self.pending.pop(ident, []):
            self.server.reply(request, dict(stopReason="cancelled"))
        self.inputs.pop(ident, None)

    def state(self, reason=None):
        if reason is None or self.active_request is None:
            return
        request, self.active_request = self.active_request, None
        if reason == "error":
            self.server.error(request, -32603, self.error or "Agent failed")
        else:
            self.server.reply(request, dict(stopReason=reason))

    def emit(self, event):
        if event["type"] == "accepted":
            self.index += 1
            ident = event["id"]
            self.inserted.add(ident)
            content = self.inputs.pop(ident)
            if ident in self.pending:
                self.active_request = self.pending.pop(ident)[0]
            else:  # session/load replays the user's messages. Live turns don't echo.
                self.update("user_message_chunk", content=text(content))
            return
        super().emit(event)

    def update(self, update_kind, **data):
        if update_kind == "tool_call_update":
            data.pop("capabilities", None)
            if "title" in data:
                update_kind = "tool_call"
            if data.get("status") == "cancelled":
                data["status"] = "failed"
        super().update(update_kind, **data)


def directory(value):
    if not isinstance(value, str) or not Path(value).is_absolute() or not Path(value).is_dir():
        raise ValueError("cwd must be an existing absolute directory")
    return Path(value).resolve()


class Server:
    def __init__(self, root, write=json_line):
        self.root = root
        self.write = write
        self.sessions = {}
        self.version = None
        self.models = []
        self.partial = []
        self.lookup = None

    def reply(self, request, result):
        self.write(dict(jsonrpc="2.0", id=request, result=result))

    def error(self, request, code, message):
        self.write(dict(jsonrpc="2.0", id=request, error=dict(code=code, message=message)))

    async def look_up(self):
        self.partial = []
        try:
            names = await available_models(self.partial)
        except Exception as exc:
            print(f"akern-acp: could not list models: {exc or type(exc).__name__}", file=sys.stderr)
            return
        self.offer(names)

    def offer(self, names):
        if names and names != self.models:
            self.models = names
            for session in self.sessions.values():
                session.models_changed()

    async def refresh(self):
        """Look up the models again. A slow answer reaches open sessions as an update."""
        if self.lookup is None or self.lookup.done():
            self.lookup = asyncio.create_task(self.look_up())
        await asyncio.wait({self.lookup}, timeout=LOOKUP)
        if not self.lookup.done():
            self.offer(list(dict.fromkeys([*self.partial, *self.models])))

    async def configure(self, current, params):
        value = params.get("value")
        if params.get("configId") not in ("model", "effort") or params.get("type", "id") != "id":
            raise ValueError("unknown config option")
        if params["configId"] == "effort":
            level = "" if value == "default" else value
            if level not in current.efforts():
                raise ValueError("unknown effort level")
            current.pick_effort(level)
            return dict(configOptions=current.options())
        if not isinstance(value, str) or not value.isprintable() or not 0 < len(value) <= 512:
            raise ValueError("expected a model ID")
        if value not in self.models and value != current.core.model:
            await self.refresh()
            if self.models and value not in self.models:
                raise ValueError(f"{value} is not one of the listed models")
        current.pick(value)
        return dict(configOptions=current.options())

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
        if self.version == 1 and params.get("mcpServers"):
            print("akern-acp: supplied MCP servers are unsupported and ignored", file=sys.stderr)
        elif params.get("mcpServers"):
            raise ValueError("unsupported MCP servers")
        if any(params.get(k) for k in ("additionalDirectories", "systemPrompt", "configOptions")):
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
            adapter = ConversationV1 if self.version == 1 else Conversation
            view = adapter(self, sid, cwd)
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
            if cursor and self.version == 2:
                view.update("replay_complete")
        if not new and self.version == 2:
            self.sessions[sid].synchronize()
        result = dict(sessionId=sid) if new else {}
        if options := self.sessions[sid].options():
            result["configOptions"] = options
        return result

    async def dispatch(self, method, params, request):
        if method == "initialize":
            version = params.get("protocolVersion")
            if self.version is not None:
                raise Failure(-32600, "Already initialized")
            if type(version) is not int or not 0 <= version <= 65535:
                raise ValueError("expected an integer protocolVersion")
            if version < 1:
                raise Failure(-32022, "Supported ACP versions are 1 and 2")
            agent = dict(name="akern", version="0.1.0")
            if version == 1:
                self.version = 1
                return dict(protocolVersion=1, agentInfo=agent, authMethods=[],
                            agentCapabilities=dict(loadSession=True, sessionCapabilities=dict(list={})))
            info = params.get("info")
            if not isinstance(info, dict) or not all(
                isinstance(info.get(k), str) for k in ("name", "version")
            ):
                raise ValueError("ACP v2 requires info.name and info.version")
            self.version = 2
            return dict(protocolVersion=2, info=agent, capabilities=dict(session={}))
        if self.version is None:
            raise Failure(-32002, "Initialize first")
        if method == "session/list":
            return self.listing(params)
        if method in ("session/new", "session/resume", "session/load"):
            await self.refresh()
        if self.version == 1 and method == "session/load":
            return self.open(dict(params, replayFrom={"type": "start"}), False)
        if method in ("session/new", "session/resume"):
            return self.open(params, method == "session/new")
        known = ["session/prompt", "session/cancel", "session/close", "session/set_config_option"]
        if method not in known + ["tool_call/cancel"] * (self.version == 2):
            raise Failure(-32601, "Method not found")
        sid = params.get("sessionId")
        if not isinstance(sid, str):
            raise ValueError("expected sessionId")
        current = self.sessions.get(sid)
        if method == "session/close":
            if current:
                await current.close()
                del self.sessions[sid]
                if not current.inserted:  # Never prompted, so nothing to resume.
                    shutil.rmtree(self.root / sid, ignore_errors=True)
            return {}
        if not current or current.task.done():
            raise Failure(-32002, "Inactive session")
        if method == "session/cancel":
            current.core.submit(dict(type="abort"))
            return {}
        if method == "tool_call/cancel":
            if params.get("toolCallId") not in current.tools:
                raise ValueError("no such running tool call")
            current.core.submit(dict(type="cancel", call=params["toolCallId"]))
            return {}
        if method == "session/set_config_option":
            return await self.configure(current, params)
        if not current.core.model:
            await self.refresh()  # There may be a sign-in since.
        if not current.core.model:
            raise Failure(-32000, "No models are available: the endpoint at AKERN_BASE_URL lists none"
                          if os.environ.get("AKERN_BASE_URL") else
                          "No models are available. Sign in to a provider with akern-proxy login "
                          "chatgpt (or claude, or openrouter), then send the message again")
        current.prompt(request, params)
        return None  # The negotiated version decides when to reply.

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
            if self.lookup:
                self.lookup.cancel()
            await asyncio.gather(*(s.close() for s in self.sessions.values()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    home = Path(os.environ.get("XDG_STATE_HOME") or Path.home() / ".local/state")
    asyncio.run(Server(home / "akern/acp").serve())


if __name__ == "__main__":
    main()
