"""Show: the events as a person reads them, on stdout. The raw events are in the
session file. It remembers each call's command, to name it again when its result
comes, and whether the agent is mid-line, or a prompt is waiting, to end that
line before anything else.

What a person types, the terminal shows as they type it, so it gets a prompt
when a run ends, rather than a label. What is piped in, nothing shows, so each
send is shown here.
"""

import json
from typing import Any, TextIO

from .events import (
    Block, Error, Event, Exit, Hello, Job, Reverted, RunEnd, Send, TextDelta, Thinking, ToolStart, TurnEnd,
)
from .kernel import Bus

BLUE, CYAN, GREEN, RED, YELLOW = 34, 36, 32, 31, 33
END = 500  # characters shown of each end of a long output


class Show:
    def __init__(self, out: TextIO, color: bool, typing: bool):
        self.out, self.color, self.typing = out, color, typing
        self.calls: dict[str, str] = {}  # call id: its command
        self.open = False  # the agent is mid-line
        self.bol = True  # and that line is at its beginning
        self.prompt = False  # a prompt waits

    async def __call__(self, bus: Bus) -> None:
        async for event in bus:
            if text := self.render(event):
                try:
                    self.out.write(text)
                    self.out.flush()
                except OSError:  # the terminal has gone
                    pass

    def tag(self, label: str, color: int) -> str:
        return (f"\033[1;{color}m{label}\033[0m" if self.color else label) + " "

    def render(self, event: Event) -> str:
        if isinstance(event, TextDelta):
            out = ("" if self.open else self.tag("agent", CYAN)) + event.text
            self.open, self.bol = True, event.text.endswith("\n")
        else:
            out = self.line(event)
            # the agent's line ends before anything else is shown, and with its turn
            if self.open and (out or isinstance(event, TurnEnd)):
                out = ("" if self.bol else "\n") + out
                self.open, self.bol = False, True
        # a waiting prompt's line ends before anything else is shown, or at exit
        if self.prompt and (out or isinstance(event, Exit)):
            out, self.prompt = "\n" + out, False
        # and a new one waits when the kernel starts, and when a run ends
        if isinstance(event, Hello | RunEnd) and self.typing:
            out, self.prompt = out + self.tag("you", BLUE), True
        return out

    def line(self, event: Event) -> str:
        match event:
            case Hello(session=session):
                return self.tag("session", GREEN) + session + "\n"
            case Send() if self.typing:
                self.prompt = False  # the terminal ended the line, with Enter
            case Send(content=content) if (text := said(content)):
                return self.tag("you", BLUE) + text + "\n"
            case ToolStart(call=id, name=name, input=input):
                self.calls[id] = command(name, input)
                return self.tag("bash" if input.get("command") else name, GREEN) + self.calls[id] + "\n"
            case Job(call=id):
                return self.tag("background", GREEN) + self.calls.get(id, id) + "\n"
            case Block(call=id, block=result):
                status = result.status or "done"
                return (self.tag(status, GREEN if status == "exit 0" else RED)
                        + self.calls.get(id, result.name or id) + "\n" + self.output(result.text))
            case Reverted():
                return self.tag("context", YELLOW) + "rejected; back to the last that was not\n"
            case Thinking():
                return self.tag("thinking", CYAN) + "\n"
            case TurnEnd(stop="aborted"):
                return self.tag("stopped", YELLOW) + "\n"
            case TurnEnd(stop="max_tokens" | "refusal" as stop):  # the reply is not whole
                return self.tag("stopped", YELLOW) + stop + "\n"
            case RunEnd(reason=reason) if reason != "done":
                return self.tag(reason, YELLOW) + "\n"
            case Error(message=message):
                return self.tag("error", RED) + message + "\n"
        return ""

    def output(self, text: str) -> str:
        """A result's output: its text after the [exit N] line, or its first and
        last END characters."""
        text = text.partition("\n")[2].removesuffix("\n")
        if not text:
            return ""
        if (more := len(text) - 2 * END) > 0:
            text = f"{text[:END]}\n… {more} more characters …\n{text[-END:]}"
        return self.tag("output", GREEN) + text.replace("\n", "\n       ") + "\n"


def command(name: str, input: dict[str, Any]) -> str:
    return input.get("command") or f"{name} {json.dumps(input, separators=(',', ':'))}"


def said(content: Any) -> str:
    """A send's content as text: a string, or its text blocks, with [type] for others."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return " ".join(str(b["text"]) if b.get("type") == "text" else f"[{b['type']}]"
                        for b in content if isinstance(b, dict) and b.get("type"))
    return ""
