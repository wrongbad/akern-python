"""akern [SESSION]: an agent. Resumes SESSION if it exists; starts a new one if none.

    AKERN_PROVIDER  openai (if unset), anthropic or claude
    AKERN_MODEL     the model; the provider's default if unset
    AKERN_EFFORT    how hard it thinks: low, medium, high...; likewise
    AKERN_SHELL     what runs its commands; bash if unset

Type, and it answers; type again while it works, and it reads you at its next
step. A line starting with { is a command: {"type":"abort"}, say. Ctrl-D ends
once it is done; Ctrl-C at once, and the session goes on when run again, with
other settings if you like. Exits 1 if its last run ended in an error.
"""

import asyncio
import json
import os
import signal
import sys
import tempfile
import termios
import threading
from contextlib import suppress
from pathlib import Path

from .agent import Agent, Bus, Context, blocks

TYPING = sys.stdin.isatty()  # a person is: the terminal shows what they type
COLOR = sys.stdout.isatty() and not os.environ.get("NO_COLOR")
BLUE, CYAN, GREEN, RED, YELLOW = "1;34", "1;36", "1;32", "1;31", "1;33"
GRAY = "90"
LINES, CHARS = 3, 200  # shown of each end of a long output, whichever is less


class Keyboard:
    """What is typed."""

    def __init__(self, bus):
        self.bus = bus

    def typed(self, line):
        """A plain line is a send; one that starts with { is an event, as it is."""
        if isinstance(line, bytes):
            line = line.decode(errors="replace").rstrip("\n")
        event = {"type": "send", "content": line}
        if line.startswith("{"):
            try:
                event = json.loads(line)
            except ValueError:
                event = {}
        match event:
            case {"type": "send", "content": str() | [{"type": str()}, *_]} if event["content"]:
                self.bus.say(**event)
            case {"type": "abort" | "exit"}:
                self.bus.say(**event)
            case _ if line:
                self.bus.say("error", where="command", message="not a command: " + line[:200])

    def edited(self):
        """Edited as in a shell: up brings back what was typed before, in this session."""
        import readline

        for event in self.bus.history:
            if event["type"] == "send" and isinstance(event["content"], str):
                readline.add_history(event["content"])
        with suppress(EOFError):
            while True:
                yield input()

    def read(self, loop):
        """In a thread, as it waits: each line, then eof."""
        with suppress(RuntimeError):  # the loop has closed
            with (
                suppress(OSError),  # the terminal has gone
                open(0, "rb", buffering=0, closefd=False) as piped,  # raw: no lock held at exit
            ):
                for line in self.edited() if TYPING else piped:
                    loop.call_soon_threadsafe(self.typed, line)
            loop.call_soon_threadsafe(self.bus.say, "eof")


class Screen:
    """What is shown."""

    def __init__(self):
        self.fresh = True  # the cursor is at the start of a line
        self.agent = False  # the last thing shown was the agent's

    @staticmethod
    def tag(label, color):
        return (f"\033[{color}m{label}\033[0m" if COLOR else label) + " "

    @staticmethod
    def gray(text):
        return f"\033[{GRAY}m{text}\033[0m" if COLOR else text

    def command_result(self, event) -> str:
        status, _, out = event["block"]["content"][0]["text"].partition("\n")
        status, out = status.strip("[]"), out.removesuffix("\n")
        ended = self.tag(status, GREEN if status == "exit 0" else RED)
        pid = event.get("pid")
        label = f"[{pid}]" if pid else event["input"].get("command") or event["name"]
        ended += f"{label}\n"
        if not out:
            return ended
        lines = out.split("\n")
        head, tail = "\n".join(lines[:LINES])[:CHARS], "\n".join(lines[-LINES:])[-CHARS:]
        more = len(out) - len(head) - len(tail)
        parts = [head, tail] if more > 1 else [out]  # 1 is just a line's end
        cut = self.tag(f"... {more} more characters in {event['output']}", GREEN).rstrip()
        out = f"\n{cut}\n       ".join(self.gray(p.replace("\n", "\n       ")) for p in parts)
        return ended + self.tag("output", GREEN) + out + "\n"

    def line(self, event) -> str:
        match event:
            case {"type": "hello", "session": session}:
                return self.tag("session", GREEN) + session + "\n"
            case {"type": "send", "content": content} if not TYPING:
                said = " ".join(b.get("text", f"[{b['type']}]") for b in blocks(content))
                return self.tag("you", BLUE) + said + "\n"
            case {"type": "tool_start", "input": input, "pid": pid}:
                return self.tag("bash", GREEN) + f"[{pid}] {input['command']}\n"
            case {"type": "job", "input": input}:
                pid = event.get("pid")
                return (
                    self.tag("background", GREEN) + (f"[{pid}]" if pid else input["command"]) + "\n"
                )
            case {"type": "block"}:
                return self.command_result(event)
            case {"type": "thinking"}:
                return self.tag("thinking", CYAN) + "\n"
            case {"type": "turn_end", "stop": "aborted" | "max_tokens" | "refusal" as stop}:
                return self.tag("stopped", YELLOW) + (stop if stop != "aborted" else "") + "\n"
            case {"type": "turn_end", "stop": "end_turn"} if meter := Context.meter(event):
                return self.tag(meter, CYAN).rstrip() + "\n"
            case {"type": "run_end", "reason": "aborted" | "error" as reason}:
                return self.tag(reason, YELLOW) + "\n"
            case {"type": "retry", "seconds": seconds, "message": message}:
                return self.tag("waiting", YELLOW) + f"{seconds}s, to ask again: {message}\n"
            case {"type": "error", "message": message}:
                return self.tag("error", RED) + message + "\n"
        return ""

    async def show(self, event):
        type = event["type"]
        if type == "send" and TYPING:
            self.fresh = True  # by Enter
        if type == "text_delta":
            out = event["text"]
            begins = not self.agent
            if begins:
                out = self.tag("agent", CYAN) + out
        else:
            out = self.line(event)
            begins = out or type == "exit" or type == "turn_end" and self.agent
        if begins:
            self.agent = type == "text_delta"
            if not self.fresh:
                out = "\n" + out
        if type in ("hello", "run_end") and TYPING:
            out += self.tag("you", BLUE)
        if out:
            self.fresh = out.endswith("\n")
            with suppress(OSError):  # the terminal has gone
                print(out, end="", flush=True)


async def serve(session: Path):
    bus = Bus(session)
    status = 0

    def interrupted(sig):  # an exit like any other; twice, at once
        nonlocal status
        if status:
            os._exit(status)
        status = 128 + sig
        bus.say("exit")

    loop = asyncio.get_running_loop()
    for sig in signal.SIGINT, signal.SIGTERM, signal.SIGHUP:
        loop.add_signal_handler(sig, interrupted, sig)
    threading.Thread(target=Keyboard(bus).read, args=[loop], daemon=True).start()
    async with bus.workers:
        agent = Agent(bus)
        await bus.run(Screen().show, agent.hear)
        sys.exit(status or int(agent.failed))  # which cancels the workers that are left


def main():
    if {"-h", "--help"} & set(sys.argv[1:]):
        print(__doc__.strip())
        return
    if sys.argv[1:]:
        session = Path(sys.argv[1]).absolute()
    else:
        session = Path(tempfile.mkstemp(prefix="akern-session-")[1])
    was = termios.tcgetattr(0) if TYPING else None
    try:
        asyncio.run(serve(session))
    finally:
        if was:  # we may end while a line is being edited
            termios.tcsetattr(0, termios.TCSANOW, was)


if __name__ == "__main__":
    main()
