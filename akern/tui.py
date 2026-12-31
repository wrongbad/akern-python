"""Interactive akern. The application owns all terminal output, including streaming."""

import argparse
import asyncio
import re
import sys

from .interface import Agent, session_path


def clean(value):
    return re.sub(r"[\x00-\x08\x0b-\x1f\x7f-\x9f]", "�", str(value))


class Terminal:
    def __init__(self, core):
        from prompt_toolkit import Application
        from prompt_toolkit.history import InMemoryHistory
        from prompt_toolkit.key_binding import KeyBindings
        from prompt_toolkit.layout import Dimension, HSplit, Layout, Window
        from prompt_toolkit.layout.controls import FormattedTextControl
        from prompt_toolkit.widgets import TextArea

        self.core = core
        self.state = "idle"
        self.jobs = set()
        self.model = ""
        self.tail = True
        self.draining = False
        self.speaking = False
        self.log = TextArea(read_only=True, focusable=False, scrollbar=True)
        history = InMemoryHistory()
        for event in core.history():
            if event["type"] == "send" and isinstance(event["content"], str):
                history.append_string(event["content"])
        self.editor = TextArea(
            prompt="› ", history=history, height=Dimension(min=1, max=6),
            dont_extend_height=True, multiline=True, style="bold",
        )
        keys = KeyBindings()

        @keys.add("enter")
        def send(event):
            buf = self.editor.buffer
            if buf.text.strip() and not self.draining:
                core.submit({"type": "send", "content": buf.text})
                buf.reset(append_to_history=True)

        @keys.add("escape", "enter")
        def newline(event):
            self.editor.buffer.insert_text("\n")

        @keys.add("pageup")
        @keys.add("pagedown")
        def scroll(event):
            buf = self.log.buffer
            step = max(1, event.app.output.get_size().rows - 6)
            if event.key_sequence[0].key == "pageup":
                buf.cursor_up(step)
            else:
                buf.cursor_down(step)
                if buf.document.on_last_line:
                    buf.cursor_position = len(buf.text)
            self.tail = buf.cursor_position == len(buf.text)

        @keys.add("c-c")
        def abort(event):
            if self.editor.text:
                self.editor.buffer.reset()
            elif self.state != "idle":
                core.submit({"type": "abort"})
            else:
                core.submit({"type": "exit"})

        @keys.add("c-d")
        def finish(event):
            if self.editor.text:
                self.editor.buffer.delete()
            elif not self.draining:
                self.draining = True
                core.submit({"type": "eof"})

        @keys.add("c-q")
        def quit_now(event):
            core.submit({"type": "exit"})

        def bar():
            state = "finishing" if self.draining else self.state
            return clean(f" akern   {core.path.name}   {self.model}   {state}   jobs {len(self.jobs)}")

        def strip(content):
            return Window(FormattedTextControl(content), height=1, style="reverse")

        layout = HSplit([
            strip(bar), self.log, self.editor,
            strip(" Enter send   Alt+Enter newline   PgUp/PgDn scroll   Ctrl+C clear/abort   Ctrl+D finish   Ctrl+Q quit"),
        ])
        self.app = Application(
            layout=Layout(layout, focused_element=self.editor), key_bindings=keys,
            full_screen=True, min_redraw_interval=1 / 30,
        )

    def emit(self, event):
        from prompt_toolkit.document import Document

        line = ""
        match event:
            case {"type": "hello", "model": model}:
                self.model = model
            case {"type": "send", "content": content}:
                line = f"you   {content}\n"
            case {"type": "text_delta", "text": text}:
                line = ("" if self.speaking else "agent ") + text
            case {"type": "run_start"}:
                self.state = "working"
            case {"type": "run_end"}:
                self.state = "idle"
            case {"type": "tool_start", "input": data}:
                line = f"bash  {data.get('command', '')}\n"
            case {"type": "job", "call": call}:
                self.jobs.add(call)
                line = f"job   {call} running in background\n"
            case {"type": "block", "call": call, "block": block}:
                self.jobs.discard(call)
                text = block["output"][0]["text"]
                if len(text) > 1600:
                    text = text[:800] + f"\n… {event['output']} …\n" + text[-800:]
                line = f"out   {text.rstrip()}\n"
            case {"type": "error" | "retry" as kind, "message": message}:
                line = f"{kind}  {message}\n"
        buf = self.log.buffer
        if self.speaking and event["type"] != "text_delta" and (line or event["type"] == "turn_end"):
            if not buf.text.endswith("\n"):
                line = "\n" + line
            self.speaking = False
        if line:
            self.speaking = event["type"] == "text_delta"
            text = buf.text + clean(line)
            trim = max(0, len(text) - 200_000)
            pos = len(text) if self.tail else max(trim, buf.cursor_position)
            buf.set_document(Document(text[trim:], pos - trim), bypass_readonly=True)
        self.app.invalidate()

    async def run(self):
        async def drive():
            try:
                code = await self.core.serve(self.emit)
                self.app.exit(result=code)
            except Exception as exc:
                self.app.exit(exception=exc)

        return await self.app.run_async(pre_run=lambda: self.app.create_background_task(drive()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("session", nargs="?")
    args = parser.parse_args()
    if not sys.stdin.isatty() or not sys.stdout.isatty():
        parser.error("interactive terminal required; use akern or akern --json for pipes")
    try:
        terminal = Terminal(Agent(session_path(args.session)))
    except ModuleNotFoundError as exc:
        if exc.name != "prompt_toolkit":
            raise
        parser.error("install the tui extra: uv tool install --force './[tui]'")
    return asyncio.run(terminal.run())


if __name__ == "__main__":
    sys.exit(main())
