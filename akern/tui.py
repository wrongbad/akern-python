"""A streaming terminal with a separate, always-editable prompt."""

import argparse
import asyncio
import os
import re
import sys

from .interface import Agent, session_path
from .tui_details import Activity, inspect_activity
from .tui_setup import choose, clean, default_model, note, setup

DIM = "ansibrightblack"
MINT = "ansigreen"
ACCENT = "ansicyan bold"
GOLD = "ansiyellow"
USER = "ansiblue bold"
ERROR = "ansired bold"


def rich(line):
    """Color common Markdown without trusting terminal escapes from tool output."""
    if line.startswith("#"):
        return [(ACCENT, line)]
    if line.startswith("    "):
        return [(MINT, line)]
    return [
        (GOLD if s.startswith("`") else "bold" if s.startswith("**") else "", s)
        for s in re.split(r"(`[^`]+`|\*\*[^*]+\*\*)", line) if s
    ]


class Terminal:
    def __init__(self, core):
        from prompt_toolkit import Application
        from prompt_toolkit.history import InMemoryHistory
        from prompt_toolkit.key_binding import KeyBindings
        from prompt_toolkit.layout import Dimension, HSplit, Layout, Window
        from prompt_toolkit.layout.controls import FormattedTextControl
        from prompt_toolkit.widgets import TextArea

        self.core = core
        self.core.repair = self.repair
        self.jobs = set()
        self.state = "idle"
        self.model = core.model
        self.draining = False
        self.busy = False
        self.partial = ""
        self.first = True
        self.code = False
        self.pending = []
        self.writer = None
        self.activity = Activity()
        history = InMemoryHistory()
        for event in core.history():
            self.activity.add(event)
            if event["type"] == "send" and isinstance(event["content"], str):
                history.append_string(event["content"])
        self.editor = TextArea(
            prompt=[(ACCENT, "❯ ")], history=history, height=Dimension(min=1, max=7),
            dont_extend_height=True, multiline=True,
        )
        keys = KeyBindings()

        @keys.add("enter")
        def send(event):
            buf = self.editor.buffer
            value = buf.text.strip()
            if not value or self.draining or self.busy:
                return
            if value == "/details":
                details(event)
            elif value in ("/login", "/model"):
                if self.state != "idle":
                    self.line(GOLD, "Finish or abort the current turn first.")
                    return
                self.busy = True
                event.app.create_background_task(self.change(value))
            elif value == "/help":
                self.line(ACCENT, "/model  /login  /details (Ctrl+O)  /quit")
                self.line(DIM, "Alt+Enter newline · Ctrl+C clear/abort · Ctrl+D finish · Ctrl+Q quit")
            elif value == "/quit":
                self.core.submit({"type": "exit"})
            else:
                self.core.submit({"type": "send", "content": buf.text})
            buf.reset(append_to_history=True)

        @keys.add("c-o")
        def details(event):
            if self.busy or self.draining:
                return
            if not self.activity.entries:
                self.line(DIM, "No completed commands or reasoning summaries yet.")
                return
            self.busy = True
            event.app.create_background_task(self.inspect())

        @keys.add("escape", "enter")
        def newline(event):
            self.editor.buffer.insert_text("\n")

        @keys.add("c-c")
        def abort(event):
            if self.editor.text:
                self.editor.buffer.reset()
            elif self.state != "idle":
                self.core.submit({"type": "abort"})
            else:
                self.core.submit({"type": "exit"})

        @keys.add("c-d")
        def finish(event):
            if self.editor.text:
                self.editor.buffer.delete()
            elif not self.draining:
                self.draining = True
                self.core.submit({"type": "eof"})

        @keys.add("c-q")
        def quit_now(event):
            self.core.submit({"type": "exit"})

        def status():
            parts = []
            if self.draining:
                parts.append((GOLD, "  finishing"))
            elif self.state != "idle":
                parts.append((ACCENT, f"  ● {self.state}"))
            if self.jobs:
                parts.append((GOLD, f"  {len(self.jobs)} background"))
            return parts

        def inline(fn):
            return Window(FormattedTextControl(fn), wrap_lines=True, dont_extend_height=True,
                          height=lambda: Dimension(min=1, max=8) if fn() else 0)

        layout = HSplit([inline(self.preview), inline(status), self.editor])
        self.app = Application(
            layout=Layout(layout, focused_element=self.editor), key_bindings=keys,
            full_screen=False, erase_when_done=True, min_redraw_interval=1 / 30,
        )

    def preview(self):
        if not self.partial:
            return []
        prefix = [(ACCENT, "akern  ")] if self.first else []
        return prefix + ([(MINT, self.partial)] if self.code else rich(self.partial))

    async def flush(self):
        from prompt_toolkit.application import in_terminal
        from prompt_toolkit.formatted_text import FormattedText

        async with in_terminal():
            self.app.print_text(FormattedText(self.pending))
            self.pending.clear()
            self.app.output.flush()

    def write(self, fragments):
        self.pending.extend(fragments)
        if self.writer is None or self.writer.done():
            self.writer = self.app.create_background_task(self.flush())

    def line(self, style, value):
        self.write([(style, clean(value) + "\n")])

    def finish_line(self):
        if self.partial.startswith("```"):
            self.code = not self.code
        self.write(self.preview() + [("", "\n")])
        self.partial = ""
        self.first = False

    def select(self, model):
        self.model = model
        self.core.set_model(model)
        self.line(ACCENT, f"◆ {model}")

    async def inspect(self):
        from prompt_toolkit.application import in_terminal

        try:
            async with in_terminal():
                await inspect_activity(list(self.activity.entries))
        finally:
            self.busy = False

    async def change(self, command):
        from prompt_toolkit.application import in_terminal

        try:
            async with in_terminal():
                if command == "/login" and os.environ.get("AKERN_BASE_URL"):
                    note("Sign in at the remote proxy. For akbox, run akbox proxy login chatgpt on the host.")
                    return
                model = await setup(self.model, pick=command == "/model", force_login=command == "/login")
            if model:
                self.select(model)
        finally:
            self.busy = False

    async def repair(self, error):
        """Ask before retrying a rejected request. Never repeat an accepted tool call."""
        from prompt_toolkit.application import in_terminal

        why = str(error)
        auth = error.code in (401, "authentication_error", "invalid_api_key") or re.search(r"login|log in|sign in|unauthori[sz]ed|401|authenticat|api.key|expired", why, re.I)
        model_error = error.code == "model_not_found" or re.search(r"model.*(not|unavailable|unknown|invalid|support)|unknown model|invalid model", why, re.I)
        if not (auth or model_error) or self.draining:
            return None
        remote = os.environ.get("AKERN_BASE_URL")
        async with in_terminal():
            if auth and remote:
                note("Remote login required. With akbox, run akbox proxy login chatgpt on the host.", GOLD)
                choices = ["Retry after signing in", "Choose model and retry"]
            elif auth:
                note(f"Sign in to {self.model.partition('/')[0]} to continue.", GOLD)
                choices = ["Sign in and retry", "Choose model and retry"]
            else:
                note(f"{self.model} was rejected. Choose another model to continue.", GOLD)
                choices = ["Choose model and retry"]
            action = await choose("Keep this turn", choices + ["Cancel turn"])
            if not action or action == "Cancel turn":
                return False
            if action.startswith("Retry"):
                return self.model
            model = await setup(self.model, pick=action.startswith("Choose"),
                                force_login=action.startswith("Sign in"))
        if model:
            self.select(model)
        return model or False

    def emit(self, event):
        kind = event["type"]
        if self.partial and kind in ("turn_end", "send", "error", "exit", "block"):
            self.finish_line()
        match event:
            case {"type": "hello", "model": model}:
                self.model = model
                self.write([(ACCENT, "◆ akern"), ("", "  " + clean(self.core.path.name)),
                            (DIM, "  ·  " + clean(model) + "  ·  Ctrl+O details  ·  /help\n\n")])
            case {"type": "send", "content": content}:
                self.write([(USER, "you    "), ("bold", clean(content) + "\n")])
            case {"type": "turn_start"}:
                self.first, self.code, self.state = True, False, "thinking"
            case {"type": "text_delta", "text": value}:
                self.state = "writing"
                lines = clean(value).split("\n")
                for line in lines[:-1]:
                    self.partial += line
                    self.finish_line()
                self.partial += lines[-1]
            case {"type": "run_end"}:
                self.state = "idle"
                self.line("", "")
            case {"type": "tool_start"}:
                self.state = "running"
            case {"type": "job", "call": call}:
                self.jobs.add(call)
            case {"type": "block" | "thinking"}:
                self.jobs.discard(event.get("call"))
                if detail := self.activity.add(event):
                    from prompt_toolkit.utils import get_cwidth

                    style, title = detail
                    width = max(8, self.app.output.get_size().columns - 6)
                    short = title[:width]
                    while get_cwidth(short) > width:
                        short = short[:-1]
                    self.line(style, "  ▸ " + short + ("…" if short != title else ""))
            case {"type": "error" | "retry" as kind, "message": message}:
                self.line(ERROR if kind == "error" else GOLD, f"  {kind}  {message}")
        self.app.invalidate()

    async def run(self):
        async def drive():
            try:
                code = await self.core.serve(self.emit)
                if self.writer:
                    await self.writer
                self.app.exit(result=code)
            except Exception as exc:
                self.app.exit(exception=exc)

        return await self.app.run_async(pre_run=lambda: self.app.create_background_task(drive()))


async def start(path):
    model = await setup(default_model())
    if not model:
        return 0
    return await Terminal(Agent(path, model=model)).run()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("session", nargs="?")
    args = parser.parse_args()
    if not sys.stdin.isatty() or not sys.stdout.isatty():
        parser.error("interactive terminal required; use akern or akern --json for pipes")
    try:
        return asyncio.run(start(session_path(args.session)))
    except ModuleNotFoundError as exc:
        if exc.name != "prompt_toolkit":
            raise
        parser.error("install the tui extra: uv tool install --force './[tui]'")
    except KeyboardInterrupt:
        return 130


if __name__ == "__main__":
    sys.exit(main())
