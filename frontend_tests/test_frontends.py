"""Offline tests. No API key, network, or real provider needed."""
import asyncio
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from akern import acp, responses
from akern.interface import Agent, validate


def done(stop="end_turn"):
    return [], dict(stop=stop, usage={}, limit=None)


async def fake(request, say):
    say("text_delta", text="hello\nworld")
    return done()


class Frontends(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()
        self.out = []
        self.server = acp.Server(self.root / "state", self.out.append)
        self.provider = patch.object(responses, "respond", fake)
        self.provider.start()
        self.addCleanup(self.provider.stop)
        self.models = ["test/new", "test/old"]
        env = dict(XDG_CONFIG_HOME=temp.name, AKERN_MODEL="", AKERN_BASE_URL="")
        for change in (patch.dict(os.environ, env), patch.object(acp, "available_models", self.listed)):
            change.start()
            self.addCleanup(change.stop)

    async def listed(self, partial):
        return self.models

    async def asyncTearDown(self):
        for session in self.server.sessions.values():
            await session.close()

    async def until(self, check):
        async with asyncio.timeout(4):
            while not check():
                await asyncio.sleep(.005)

    def test_no_internal_events_as_input(self):
        for bad in [None, [], {"type": "turn_end"}, {"type": "send", "content": [{}]},
                    {"type": "abort", "jobs": "no"}]:
            with self.assertRaises(ValueError):
                validate(bad)

    def cli(self, data, *args, model="test/model"):
        program = """
from akern import responses
async def respond(request, say):
    say("text_delta", text=request["input"][0]["content"][0]["text"])
    return [], {"stop":"end_turn","usage":{}}
responses.respond = respond
from akern.__main__ import main
raise SystemExit(main())
"""
        return subprocess.run([sys.executable, "-c", program, *args, str(self.root / "main")],
                              input=data, capture_output=True, text=True, timeout=6,
                              env={**os.environ, "AKERN_MODEL": model})

    def test_plain_shows_model(self):
        self.assertIn("\nmodel test/model\n", self.cli("hi\n").stderr)
        self.assertIn("\nmodel not set (AKERN_MODEL)\n", self.cli("hi\n", model="").stderr)

    def test_plain_braces_are_literal(self):
        result = self.cli('{"example":1}\n')
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout, '{"example":1}\n')
        self.assertIn("session", result.stderr)

    def test_legacy_send(self):
        result = self.cli('{"type":"send","content":"hello"}\n')
        self.assertEqual(result.stdout, "hello\n")

    def test_jsonl(self):
        result = self.cli(json.dumps(dict(type="send", content="a\nb", id="a")), "--json")
        self.assertEqual(result.returncode, 0, result.stderr)
        events = list(map(json.loads, result.stdout.splitlines()))
        self.assertEqual(events[0]["version"], 1)
        self.assertNotIn("prompt_cache_key", events[0])
        self.assertIn(dict(type="accepted", id="a"), events)
        self.assertIn(dict(type="text_delta", text="a\nb"), events)
        self.assertEqual(events[-1]["type"], "exit")
        self.assertFalse({"message", "system"} & {e["type"] for e in events})

    def test_malformed_json_is_recoverable(self):
        result = self.cli('oops\n{"type":"send","content":"valid"}\n', "--json")
        self.assertEqual(result.returncode, 1)
        kinds = [json.loads(s)["type"] for s in result.stdout.splitlines()]
        self.assertIn("error", kinds)
        self.assertIn("accepted", kinds)

    async def rpc(self, method, ident=1, **params):
        obj = dict(jsonrpc="2.0", method=method, params=params)
        if ident is not None:
            obj["id"] = ident
        await self.server.handle(json.dumps(obj))

    async def initialize(self):
        await self.rpc("initialize", protocolVersion=2, info=dict(name="test", version="1"))

    async def session(self):
        await self.initialize()
        self.assertEqual(self.out[-1]["result"]["protocolVersion"], 2)
        await self.rpc("session/new", cwd=str(self.root))
        return self.out[-1]["result"]["sessionId"]

    def updates(self):
        return [r["params"]["update"] for r in self.out if "params" in r]

    async def test_acp_idempotency_and_replay(self):
        sid = await self.session()
        params = dict(sessionId=sid, prompt=[acp.text("first")], idempotencyKey="test")
        await self.rpc("session/prompt", 2, **params)
        await self.rpc("session/prompt", 3, **params)
        await self.until(lambda: any(u.get("state") == "idle" for u in self.updates()))
        messages = [u for u in self.updates() if u["sessionUpdate"] == "user_message"]
        self.assertEqual(len(messages), 1)
        result = dict(messageId=messages[0]["messageId"])
        for ident in (2, 3):
            self.assertIn(dict(jsonrpc="2.0", id=ident, result=result), self.out)
        await self.rpc("session/close", sessionId=sid)
        self.server = acp.Server(self.server.root, self.out.append)
        await self.rpc("initialize", protocolVersion=2, info=dict(name="test", version="1"))
        await self.rpc("session/list")
        self.assertEqual(self.out[-1]["result"]["sessions"][0]["sessionId"], sid)
        await self.rpc("session/resume", sessionId=sid, cwd=str(self.root), replayFrom={"type":"start"})
        self.assertEqual([u["sessionUpdate"] for u in self.updates()[-2:]], ["replay_complete", "state_update"])
        self.assertEqual(self.updates()[-1]["state"], "idle")
        await self.rpc("session/prompt", 4, **params)
        self.assertEqual(self.out[-1]["result"], result)

    async def test_queued_prompt_cancel(self):
        async def slow(request, say):
            try:
                await asyncio.sleep(60)
            except asyncio.CancelledError:
                return done("aborted")

        with patch.object(responses, "respond", slow):
            sid = await self.session()
            await self.rpc("session/prompt", 2, sessionId=sid, prompt=[acp.text("one")])
            await self.until(lambda: any(o.get("id") == 2 for o in self.out))
            await self.rpc("session/prompt", 3, sessionId=sid, prompt=[acp.text("two")])
            await self.rpc("session/cancel", None, sessionId=sid)
            await self.until(lambda: any(u.get("stopReason") == "cancelled" for u in self.updates()))
            self.assertEqual(next(o["error"]["code"] for o in self.out if o.get("id") == 3), -32800)

    async def test_background_work_and_cwd(self):
        async def shell(request, say):
            if len(request["input"]) == 1:
                call = dict(type="function_call", name="shell", call_id="c1",
                            arguments=json.dumps(dict(command="sleep .1; pwd", wait=0)))
                return [call], done("tool_use")[1]
            return done()

        with patch.object(responses, "respond", shell):
            sid = await self.session()
            await self.rpc("session/prompt", 2, sessionId=sid, prompt=[acp.text("pwd")])
            await self.until(lambda: any(u.get("status") == "completed" for u in self.updates()))
            self.assertTrue(any(u.get("state") == "idle" and u["background"] for u in self.updates()))
            self.assertIn(str(self.root), next(u["content"][0]["content"]["text"]
                          for u in self.updates() if u.get("status") == "completed"))

    async def test_cancel_one_command(self):
        for wait in (0, None):  # A job that outlives the turn, then a command the turn waits for.
            requests = []

            async def shell(request, say):
                requests.append(list(request["input"]))
                if len(request["input"]) == 1:
                    return [dict(type="function_call", name="shell", call_id=ident,
                                 arguments=json.dumps(dict(command=command, wait=wait)))
                            for ident, command in (("c1", "sleep 30"), ("c2", "sleep .3; echo kept"))
                            ], done("tool_use")[1]
                return done()

            with self.subTest(wait=wait), patch.object(responses, "respond", shell):
                self.out.clear()
                self.server = acp.Server(self.root / f"state-{wait}", self.out.append)
                sid = await self.session()
                await self.rpc("session/prompt", 2, sessionId=sid, prompt=[acp.text("go")])
                await self.until(lambda: {u["toolCallId"] for u in self.updates()
                                          if u.get("capabilities") == {"cancel": {}}} == {"c1", "c2"})
                if wait == 0:
                    await self.until(lambda: len(requests) == 2)
                await self.rpc("tool_call/cancel", 3, sessionId=sid, toolCallId="c1")
                await self.until(lambda: not self.server.sessions[sid].tools)
                ended = {u["toolCallId"]: u["status"] for u in self.updates()
                         if u.get("status") in ("completed", "cancelled", "failed")}
                self.assertEqual(ended, {"c1": "cancelled", "c2": "completed"})
                await self.until(lambda: "[killed]" in str(requests[-1]) and "kept" in str(requests[-1]))
                await self.rpc("tool_call/cancel", 4, sessionId=sid, toolCallId="c1")
                self.assertEqual(self.out[-1]["error"]["code"], -32602)
                await self.server.sessions[sid].close()

    async def test_resume_of_a_live_session_reports_its_jobs(self):
        async def shell(request, say):
            if len(request["input"]) == 1:
                call = dict(type="function_call", name="shell", call_id="c1",
                            arguments=json.dumps(dict(command="sleep .5", wait=0)))
                return [call], done("tool_use")[1]
            return done()

        with patch.object(responses, "respond", shell):
            sid = await self.session()
            await self.rpc("session/prompt", 2, sessionId=sid, prompt=[acp.text("wait")])
            await self.until(lambda: any(u.get("state") == "idle" for u in self.updates()))
            for replay in ({}, dict(replayFrom={"type": "start"})):
                await self.rpc("session/resume", sessionId=sid, cwd=str(self.root), **replay)
                self.assertIn("result", self.out[-1])
                call, state = self.updates()[-2:]
                self.assertEqual((call["sessionUpdate"], call["status"]), ("tool_call_update", "in_progress"))
                self.assertEqual(state["state"], "idle")
                self.assertEqual(state["background"], [dict(type="tool_call", toolCallId=call["toolCallId"])])
            await self.until(lambda: any(u.get("status") == "completed" for u in self.updates()))

    async def test_a_job_lost_to_a_restart_is_reported_once(self):
        requests = []

        async def shell(request, say):
            requests.append(json.dumps(request["input"]))
            if len(requests) == 1:
                call = dict(type="function_call", name="shell", call_id="c1",
                            arguments=json.dumps(dict(command="sleep 30", wait=0)))
                return [call], done("tool_use")[1]
            return done()

        with patch.object(responses, "respond", shell):
            sid = await self.session()
            await self.rpc("session/prompt", 2, sessionId=sid, prompt=[acp.text("start")])
            await self.until(lambda: len(requests) == 2)
            for count in (3, 4):
                await self.server.sessions[sid].close()
                self.server = acp.Server(self.root / "state", self.out.append)
                await self.initialize()
                await self.rpc("session/resume", sessionId=sid, cwd=str(self.root))
                await self.rpc("session/prompt", 2, sessionId=sid, prompt=[acp.text("next")])
                await self.until(lambda: len(requests) == count)
                self.assertEqual(requests[-1].count("the job c1 was interrupted"), 1)

    async def test_closing_an_unused_session_discards_it(self):
        sid = await self.session()
        await self.rpc("session/close", 2, sessionId=sid)
        await self.rpc("session/list", 3)
        self.assertEqual(self.out[-1]["result"]["sessions"], [])

    async def test_acp_offers_models_and_switches(self):
        used = []

        async def respond(request, say):
            used.append(request["model"])
            return done()

        def option(result, ident="configId"):
            [model, effort] = result["configOptions"]
            self.assertEqual((effort[ident], effort["category"]), ("effort", "thought_level"))
            self.assertEqual((model[ident], model["category"]), ("model", "model"))
            return model["currentValue"], [o["value"] for o in model["options"]]

        async def prompt(number):
            await self.rpc("session/prompt", sessionId=sid, prompt=[acp.text("hi")])
            await self.until(lambda: len(used) == number and not self.server.sessions[sid].running)

        with patch.object(responses, "respond", respond):
            await self.initialize()
            await self.rpc("session/new", 2, cwd=str(self.root), mcpServers=[])
            sid = self.out[-1]["result"]["sessionId"]
            self.assertEqual(option(self.out[-1]["result"]), ("test/new", self.models))
            await prompt(1)
            pick = dict(sessionId=sid, configId="model", type="id")
            await self.rpc("session/set_config_option", 3, **pick, value="test/old")
            self.assertEqual(option(self.out[-1]["result"])[0], "test/old")
            await prompt(2)
            self.assertEqual(used, ["test/new", "test/old"])
            await self.rpc("session/set_config_option", 4, **pick, value="test/missing")
            self.assertEqual(self.out[-1]["error"]["code"], -32602)

            # The pick is the next session's default. Each session keeps its own.
            await self.rpc("session/new", 5, cwd=str(self.root), mcpServers=[])
            other = self.out[-1]["result"]
            self.assertEqual(option(other)[0], "test/old")
            await self.rpc("session/set_config_option", 6, **dict(pick, sessionId=other["sessionId"]),
                           value="test/new")
            await self.rpc("session/close", 7, sessionId=sid)
            await self.rpc("session/resume", 8, sessionId=sid, cwd=str(self.root))
            self.assertEqual(option(self.out[-1]["result"])[0], "test/old")

            # AKERN_MODEL comes first, even when nothing lists it.
            os.environ["AKERN_MODEL"] = "mine/explicit"
            await self.rpc("session/new", 9, cwd=str(self.root), mcpServers=[])
            self.assertEqual(option(self.out[-1]["result"]), ("mine/explicit", ["mine/explicit", *self.models]))

        self.server = acp.Server(self.server.root, self.out.append)
        await self.rpc("initialize", protocolVersion=1)
        await self.rpc("session/new", 2, cwd=str(self.root), mcpServers=[])
        option(self.out[-1]["result"], ident="id")

    async def test_acp_effort_applies_to_its_session(self):
        used = []

        async def respond(request, say):
            used.append(request.get("reasoning"))
            return done()

        def effort(result):
            return result["configOptions"][1]["currentValue"]

        with patch.object(responses, "respond", respond):
            sid = await self.session()
            for number, level in enumerate(("high", "default"), 1):
                await self.rpc("session/set_config_option", sessionId=sid, configId="effort",
                               type="id", value=level)
                self.assertEqual(effort(self.out[-1]["result"]), level)
                await self.rpc("session/prompt", sessionId=sid, prompt=[acp.text("hi")])
                await self.until(lambda: len(used) == number and not self.server.sessions[sid].running)
            self.assertEqual(used, [{"effort": "high"}, None])
            pick = dict(sessionId=sid, configId="effort", type="id")
            await self.rpc("session/set_config_option", 3, **pick, value="extreme")
            self.assertEqual(self.out[-1]["error"]["code"], -32602)

            # It outlives a restart, and other sessions keep their own.
            await self.rpc("session/set_config_option", 4, **pick, value="low")
            await self.rpc("session/close", 5, sessionId=sid)
            await self.rpc("session/resume", 6, sessionId=sid, cwd=str(self.root))
            self.assertEqual(effort(self.out[-1]["result"]), "low")
            await self.rpc("session/new", 7, cwd=str(self.root), mcpServers=[])
            self.assertEqual(effort(self.out[-1]["result"]), "default")

    async def test_acp_without_models_says_how_to_sign_in(self):
        self.models = []
        await self.initialize()
        await self.rpc("session/new", 2, cwd=str(self.root), mcpServers=[])
        result = self.out[-1]["result"]
        self.assertNotIn("configOptions", result)
        prompt = dict(sessionId=result["sessionId"], prompt=[acp.text("hi")])
        await self.rpc("session/prompt", 3, **prompt)
        self.assertEqual(self.out[-1]["error"]["code"], -32000)
        self.assertIn("akern-proxy login", self.out[-1]["error"]["message"])

        self.models = ["test/new"]  # After a sign-in, the same session works.
        await self.rpc("session/prompt", 4, **prompt)
        await self.until(lambda: any(m.get("id") == 4 and "result" in m for m in self.out))
        [update] = [m["params"]["update"] for m in self.out if m.get("method")
                    and m["params"]["update"]["sessionUpdate"] == "config_option_update"]
        self.assertEqual(update["configOptions"][0]["currentValue"], "test/new")

    async def test_acp_slow_model_list_arrives_later(self):
        ready = asyncio.Event()

        async def slow(partial):
            partial.extend(fast)
            await ready.wait()
            return self.models

        for fast in ([], ["test/old"]):
            ready.clear()
            self.out.clear()
            self.server = acp.Server(self.server.root, self.out.append)
            with patch.object(acp, "available_models", slow), patch.object(acp, "LOOKUP", .01):
                await self.initialize()
                await self.rpc("session/new", 2, cwd=str(self.root), mcpServers=[])
                options = self.out[-1]["result"].get("configOptions", [])
                self.assertEqual([c["value"] for o in options[:1] for c in o["options"]], fast)
                ready.set()
                await self.until(lambda: self.out[-1].get("method") == "session/update")
            update = self.out[-1]["params"]["update"]
            self.assertEqual(update["sessionUpdate"], "config_option_update")
            self.assertEqual([c["value"] for c in update["configOptions"][0]["options"]], self.models)

    async def test_invalid_acp_requests(self):
        await self.rpc("initialize", protocolVersion=0, info=dict(name="test", version="1"))
        self.assertEqual(self.out[-1]["error"]["code"], -32022)
        sid = await self.session()
        await self.rpc("session/new", cwd=".")
        self.assertEqual(self.out[-1]["error"]["code"], -32602)
        await self.rpc("session/prompt", sessionId=sid, idempotencyKey="", prompt=[acp.text("hi")])
        self.assertEqual(self.out[-1]["error"]["code"], -32602)

    @unittest.skipUnless(importlib.util.find_spec("prompt_toolkit"), "install the tui extra")
    async def test_tui_edit_while_output_arrives(self):
        from prompt_toolkit.application import create_app_session
        from prompt_toolkit.input import create_pipe_input
        from prompt_toolkit.output import DummyOutput
        from akern.tui import Terminal

        core = Agent(self.root / "ui")
        with create_pipe_input() as keys, create_app_session(input=keys, output=DummyOutput()):
            term = Terminal(core)
            task = asyncio.create_task(term.run())
            await self.until(lambda: term.app.is_running)
            keys.send_text("test界abc\x1b[D")
            await self.until(lambda: term.editor.buffer.cursor_position == 7)
            term.emit(dict(type="text_delta", text="out\n" * 200))
            term.emit(dict(type="error", message="\x1b[2J"))
            self.assertNotIn("\x1b", "".join(value for _, value in term.pending))
            self.assertEqual(term.editor.text, "test界abc")
            self.assertEqual(term.editor.buffer.cursor_position, 7)
            keys.send_text("\x7fZ\r")
            await self.until(lambda: not term.editor.text)
            keys.send_text("\x04")
            self.assertEqual(await asyncio.wait_for(task, 3), 0)
        self.assertEqual([e["content"] for e in core.history() if e["type"] == "send"], ["test界aZc"])

    async def test_zed_initialize_and_prompt_v1(self):
        await self.rpc("initialize", 0, protocolVersion=1, clientCapabilities={},
                       clientInfo={"name": "Zed", "version": "test"})
        result = self.out[-1]["result"]
        self.assertEqual(result["protocolVersion"], 1)
        self.assertTrue(result["agentCapabilities"]["loadSession"])
        self.assertEqual(result["agentInfo"]["name"], "akern")
        await self.rpc("session/new", cwd=str(self.root), mcpServers=[])
        sid = self.out[-1]["result"]["sessionId"]
        await self.rpc("session/prompt", 2, sessionId=sid, prompt=[acp.text("hi")])
        await self.until(lambda: any(r.get("id") == 2 for r in self.out))
        self.assertEqual(self.out[-1]["result"], {"stopReason": "end_turn"})
        self.assertEqual([u["sessionUpdate"] for u in self.updates()], ["agent_message_chunk"])
        await self.rpc("session/close", sessionId=sid)
        await self.rpc("session/load", sessionId=sid, cwd=str(self.root), mcpServers=[])
        self.assertEqual([u["sessionUpdate"] for u in self.updates()][-2:],
                         ["user_message_chunk", "agent_message_chunk"])
        self.assertEqual(list(self.out[-1]["result"]), ["configOptions"])

    async def test_v1_cancel(self):
        started = asyncio.Event()

        async def slow(request, say):
            started.set()
            try:
                await asyncio.sleep(30)
            except asyncio.CancelledError:
                return done("aborted")

        with patch.object(responses, "respond", slow):
            await self.rpc("initialize", protocolVersion=1)
            await self.rpc("session/new", cwd=str(self.root), mcpServers=[])
            sid = self.out[-1]["result"]["sessionId"]
            await self.rpc("session/prompt", 3, sessionId=sid, prompt=[acp.text("hi")])
            await asyncio.wait_for(started.wait(), 2)
            self.assertFalse(any(r.get("id") == 3 for r in self.out))
            await self.rpc("session/cancel", None, sessionId=sid)
            await self.until(lambda: any(r.get("id") == 3 for r in self.out))
            self.assertEqual(self.out[-1]["result"], {"stopReason": "cancelled"})

    async def test_v2_never_silently_downgrades(self):
        await self.rpc("initialize", protocolVersion=2, clientInfo={"name":"Zed", "version":"test"})
        self.assertEqual(self.out[-1]["error"]["code"], -32602)
        await self.rpc("initialize", protocolVersion=2, info={"name":"Zed", "version":"test"})
        self.assertEqual(self.out[-1]["result"]["protocolVersion"], 2)
