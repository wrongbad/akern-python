"""Exercise first-use and recovery without a browser, account, or live endpoint."""
import asyncio
import importlib.util
import io
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, patch

from akern import responses
from akern import tui_setup as setup
from akern.interface import Agent
from akern_proxy import oauth


class Setup(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        env = patch.dict(os.environ, XDG_CONFIG_HOME=temp.name, AKERN_MODEL="", AKERN_BASE_URL="")
        env.start()
        self.addCleanup(env.stop)

    async def test_first_run_then_reuse(self):
        with patch.object(setup, "choose", side_effect=["chatgpt", "Sign in", "my-model"]), \
                patch.object(setup, "login", return_value=True) as login, \
                patch.object(setup, "note"), patch.object(setup, "catalog", return_value=["my-model"]):
            result = await setup.setup()
        login.assert_awaited_once_with("chatgpt")
        self.assertEqual(result, "chatgpt/my-model")
        self.assertEqual(setup.default_model(), result)
        with patch.object(setup, "connected", return_value=True), patch.object(setup, "choose") as menu:
            self.assertEqual(await setup.setup(result), result)
            menu.assert_not_called()
        os.environ["AKERN_MODEL"] = "other/explicit"
        self.assertEqual(setup.default_model(), "other/explicit")

    async def test_external_endpoint_signs_in_through_it(self):
        setup.remember("chatgpt/a")
        os.environ["AKERN_BASE_URL"] = "http://localhost:8377/v1"
        self.assertFalse(setup.default_model())
        states = [{"chatgpt": "ready", "claude": "not signed in"}] * 2
        states.append({"chatgpt": "ready", "claude": "ready"})
        listed = [(["chatgpt/new", "claude/opus"], state) for state in states]
        with patch.object(setup, "login") as login, patch.object(setup, "note"), \
                patch("akern.http.models", side_effect=listed), \
                patch.object(setup, "remote_login", side_effect=[None, True]) as remote, \
                patch.object(setup, "choose", side_effect=["claude", "claude", "opus"]) as menu:
            self.assertEqual(await setup.setup(), "claude/opus")
            login.assert_not_called()
            self.assertEqual(remote.await_count, 2)
            self.assertEqual(menu.call_args.args[1], ["opus"])
        with patch.object(setup, "remote_login", return_value=True) as remote:
            self.assertEqual(await setup.setup("claude/opus", force_login=True), "claude/opus")
            remote.assert_awaited_once_with("claude")

    @unittest.skipUnless(importlib.util.find_spec("prompt_toolkit"), "tui extra")
    async def test_remote_login_screen(self):
        from prompt_toolkit.application import create_app_session
        from prompt_toolkit.input import create_pipe_input
        from prompt_toolkit.output import DummyOutput

        from akern import http

        info = dict(id="x", state="waiting", message="", url="https://claude.ai/o", code=None, paste=True)
        sent, state = [], "waiting"

        async def signin(method, id="", **body):
            nonlocal state
            sent.append((method, body))
            if method == "POST" and id:
                if "#" not in body["code"]:
                    raise ValueError("incomplete")
                state = "done"
            return {**info, "state": state}

        wait = setup.wait_for_signin
        with create_pipe_input() as keys, create_app_session(input=keys, output=DummyOutput()), \
                patch.object(http, "signin", signin), patch.object(setup, "note"), \
                patch.object(setup, "wait_for_signin", lambda info: wait(info, .02)):
            task = asyncio.create_task(setup.remote_login("claude"))
            keys.send_text("half\r")
            async with asyncio.timeout(3):
                while ("POST", {"code": "half"}) not in sent:
                    await asyncio.sleep(.01)
                keys.send_text("a#b\r")
                self.assertTrue(await task)
                self.assertEqual(sent[-1][0], "DELETE")
                state = "waiting"
                task = asyncio.create_task(setup.remote_login("claude"))
                await asyncio.sleep(.05)
                keys.send_text("\x03")
                self.assertIsNone(await task)
            self.assertEqual(sent[-1][0], "DELETE")

    async def test_external_endpoint_without_connections_or_list(self):
        os.environ["AKERN_BASE_URL"] = "http://localhost:4000/v1"
        with patch.object(setup, "note"), patch("akern.http.models", return_value=(["a/b", "c"], {})), \
                patch.object(setup, "choose", return_value="a/b") as menu:
            self.assertEqual(await setup.remote(""), "a/b")
            self.assertEqual(menu.call_args.args[1], ["a/b", "c"])
        with patch.object(setup, "note"), patch("akern.http.models", return_value=([], {})), \
                patch.object(setup, "choose", side_effect=[setup.AGAIN, setup.TYPE, "typed"]) as menu:
            self.assertEqual(await setup.remote(""), "typed")
            self.assertEqual(menu.call_args_list[0].args[1], [setup.AGAIN, setup.TYPE])

    async def test_manual_model_on_catalog_failure(self):
        with patch.object(setup, "catalog", side_effect=OSError("unavailable")), \
                patch.object(setup, "connected", return_value=True), patch.object(setup, "note"), \
                patch.object(setup, "choose", side_effect=["openrouter", setup.TYPE, "vendor/model"]):
            self.assertEqual(await setup.setup(), "openrouter/vendor/model")

    async def test_retry_preserves_one_user_input(self):
        repair = AsyncMock(return_value="chatgpt/new")
        agent = Agent(self.root / "session", model="chatgpt/old", repair=repair)
        agent.submit(dict(type="send", content="once"))
        agent.submit(dict(type="eof"))
        attempts = []

        async def respond(request, say):
            attempts.append((request["model"], request["input"]))
            if len(attempts) == 1:
                raise responses.failed("model not supported", 400)
            return [], dict(stop="end_turn", usage={})

        events = []
        with patch.object(responses, "respond", respond):
            self.assertEqual(await agent.serve(events.append), 0)
        self.assertEqual([a[0] for a in attempts], ["chatgpt/old", "chatgpt/new"])
        self.assertEqual(attempts[0][1], attempts[1][1])
        self.assertEqual(sum(e["type"] == "accepted" for e in events), 1)

    def test_device_url(self):
        class TTY(io.StringIO):
            def isatty(self):
                return True

        with patch.dict(os.environ, {"DISPLAY": ":0", "TERM": "xterm"}, clear=True), \
                patch.object(oauth.webbrowser, "open") as browser, patch("sys.stdout", new=TTY()) as out:
            oauth.show_device_login("PRIVATE")
            browser.assert_called_once_with("https://auth.openai.com/codex/device", new=2)
            self.assertIn("\033]8;;https://auth.openai.com/codex/device", out.getvalue())
            self.assertIn("PRIVATE", out.getvalue())
            browser.reset_mock()
            oauth.show_device_login("PRIVATE", browser=False)
            os.environ["SSH_TTY"] = "remote"
            oauth.show_device_login("PRIVATE")
            browser.assert_not_called()

    def test_piped_login_is_plain(self):
        with patch("sys.stdout", new=io.StringIO()) as out, patch.object(oauth.webbrowser, "open") as browser:
            oauth.show_device_login("CODE")
            self.assertIn("\nhttps://auth.openai.com/codex/device\n", out.getvalue())
            self.assertNotIn("\033", out.getvalue())
            browser.assert_not_called()

    @unittest.skipUnless(importlib.util.find_spec("prompt_toolkit"), "tui extra")
    async def test_search_and_pick(self):
        from prompt_toolkit.application import create_app_session
        from prompt_toolkit.input import create_pipe_input
        from prompt_toolkit.output import DummyOutput

        with create_pipe_input() as keys, create_app_session(input=keys, output=DummyOutput()):
            task = asyncio.create_task(setup.choose("Model", ["one", "vendor/Two", "vendor/three"]))
            keys.send_text("ven two\r")
            self.assertEqual(await asyncio.wait_for(task, 2), "vendor/Two")
            for typed, result in [("\x1b[B\r", "c"), ("zz\r", "zz"), ("a\r", "a")]:
                task = asyncio.create_task(setup.choose("Model", ["a", "b", "c"], manual=True, current="b"))
                keys.send_text(typed)
                self.assertEqual(await asyncio.wait_for(task, 2), result)

    @unittest.skipUnless(importlib.util.find_spec("prompt_toolkit"), "tui extra")
    async def test_login_repair_in_live_editor(self):
        from prompt_toolkit.application import create_app_session
        from prompt_toolkit.input import create_pipe_input
        from prompt_toolkit.output import DummyOutput
        from akern.tui import Terminal

        attempts = []
        completed = asyncio.Event()

        async def fake(request, say):
            attempts.append(request["model"])
            if len(attempts) == 1:
                raise responses.failed("Unauthorized", 401)
            say("text_delta", text="ok")
            completed.set()
            return [], dict(stop="end_turn", usage={})

        with create_pipe_input() as keys, create_app_session(input=keys, output=DummyOutput()), \
                patch.object(responses, "respond", fake), patch("akern.tui.setup", return_value="chatgpt/new"), \
                patch("akern.tui.note"):
            terminal = Terminal(Agent(self.root / "live", model="chatgpt/old"))
            task = asyncio.create_task(terminal.run())
            keys.send_text("hello\r")
            async with asyncio.timeout(4):
                while not attempts:
                    await asyncio.sleep(.01)
                keys.send_text("\r")
                await completed.wait()
                keys.send_text("\x04")
                self.assertEqual(await task, 0)
            self.assertEqual(attempts, ["chatgpt/old", "chatgpt/new"])

    @unittest.skipUnless(importlib.util.find_spec("prompt_toolkit"), "tui extra")
    async def test_collapsed_activity_preserves_draft(self):
        from prompt_toolkit.application import create_app_session
        from prompt_toolkit.input import create_pipe_input
        from prompt_toolkit.output import DummyOutput
        from akern.tui import Terminal

        with create_pipe_input() as keys, create_app_session(input=keys, output=DummyOutput()):
            term = Terminal(Agent(self.root / "activity", model="test/model"))
            task = asyncio.create_task(term.run())
            async with asyncio.timeout(5):
                keys.send_text("draft")
                while term.editor.text != "draft":
                    await asyncio.sleep(.01)
                term.emit(dict(type="thinking", summary="Checking tests"))
                term.emit(dict(type="block", call="a", input={"command": "run\ntests"},
                               block={"output": [{"text": "[exit 0]\n" + "private output\n" * 10000}]}))
                rendered = "".join(v for _, v in term.pending)
                self.assertEqual(rendered.count("\n"), 2)
                self.assertIn("10,000 lines", rendered)
                self.assertNotIn("private output", rendered)
                self.assertEqual(term.activity.entries[-1][2].count("private output"), 10000)
                keys.send_text("\x0f")
                while not term.busy:
                    await asyncio.sleep(.01)
                await asyncio.sleep(.06)
                keys.send_text("\r\x1b[6~\r\x1b[A\rq")
                while term.busy:
                    await asyncio.sleep(.01)
                self.assertEqual(term.editor.text, "draft")
                keys.send_text("\x03\x04")
                self.assertEqual(await task, 0)

    async def test_only_provider_summary_is_displayed(self):
        async def stream(request):
            yield {"type": "response.completed", "response": {
                "status": "completed", "output": [
                    {"type": "reasoning", "encrypted_content": "opaque", "summary": [
                        {"type": "summary_text", "text": "Checking tests"}]},
                    {"type": "reasoning", "summary": [], "anthropic_thinking": "hidden"},
                ]}}

        events = []
        with patch("akern_proxy.stream", stream):
            await responses.respond({}, lambda kind, **kw: events.append((kind, kw)))
        self.assertEqual(events, [("thinking", {"summary": "Checking tests"})])
