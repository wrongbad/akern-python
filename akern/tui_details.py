"""A temporary alternate screen for inspecting completed activity."""

from collections import deque

from .tui_setup import clean


class Activity:
    def __init__(self):
        self.entries = deque()
        self.size = 0
        self.number = 0

    def add(self, event):
        if event["type"] == "block":
            status, _, output = event["block"]["output"][0]["text"].partition("\n")
            command = str(event.get("input", {}).get("command", "shell"))
            count = output.count("\n") + int(bool(output) and not output.endswith("\n"))
            title = f"{status} {count:,} lines  $ {' '.join(command.split())}"
            body = f"$ {command}\n{status}  {event.get('output', '')}\n\n{output}"
            style = "ansigreen" if status == "[exit 0]" else "ansired bold"
        elif event["type"] == "thinking" and event.get("summary"):
            body = event["summary"]
            title = "Thinking  " + " ".join(body.split())
            style = "ansiyellow"
        else:
            return
        self.number += 1
        heading = f"{self.number}  {clean(title)}"
        self.entries.append((style, heading[:160], body))
        self.size += len(body)
        while len(self.entries) > 1 and (self.size > 12_000_000 or len(self.entries) > 100):
            self.size -= len(self.entries.popleft()[2])
        return style, heading


async def inspect_activity(entries):
    from prompt_toolkit import Application
    from prompt_toolkit.document import Document
    from prompt_toolkit.key_binding import KeyBindings
    from prompt_toolkit.layout import HSplit, Layout, Window
    from prompt_toolkit.layout.controls import FormattedTextControl
    from prompt_toolkit.widgets import TextArea

    keys = KeyBindings()
    index = len(entries) - 1
    expanded = False
    body = TextArea(read_only=True, scrollbar=True, wrap_lines=True)

    def refresh():
        if expanded:
            text = clean(entries[index][2])
            pos = 0
        else:
            rows = [("▸ " if i != index else "❯ ") + title
                    for i, (_, title, _) in enumerate(entries)]
            text = "\n".join(rows)
            pos = sum(len(row) + 1 for row in rows[:index])
        body.buffer.set_document(Document(text, pos), bypass_readonly=True)

    def heading():
        style, title, _ = entries[index]
        return [(style, "▾ " + title)] if expanded else [("ansicyan bold", "◆ Activity")]

    @keys.add("enter")
    def toggle(event):
        nonlocal expanded
        expanded = not expanded
        refresh()

    @keys.add("up")
    @keys.add("down")
    @keys.add("pageup")
    @keys.add("pagedown")
    def move(event):
        nonlocal index
        key = event.key_sequence[0].key
        step = max(1, event.app.output.get_size().rows - 3) if key.startswith("page") else 1
        down = key in ("down", "pagedown")
        if expanded:
            (body.buffer.cursor_down if down else body.buffer.cursor_up)(step)
        else:
            index = max(0, min(len(entries) - 1, index + (step if down else -step)))
            refresh()

    @keys.add("q")
    @keys.add("escape")
    @keys.add("c-c")
    @keys.add("c-o")
    def close(event):
        event.app.exit()

    refresh()
    layout = HSplit([
        Window(FormattedTextControl(heading), height=1),
        body,
        Window(FormattedTextControl(" ↑↓ move · PgUp/PgDn scroll · Enter expand/collapse · q close"),
               height=1, style="ansicyan"),
    ])
    await Application(layout=Layout(layout, focused_element=body), key_bindings=keys,
                      full_screen=True).run_async()
