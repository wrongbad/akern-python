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

import sys

if {"-h", "--help"} & set(sys.argv[1:]):  # before a session is made (agent.py)
    print(__doc__.strip())
    raise SystemExit

import asyncio
import json
import os
import signal
import termios
import threading
from contextlib import suppress

from .agent import Agent, Message, bus, history

TYPING = sys.stdin.isatty()  # a person is: the terminal shows what they type
COLOR = sys.stdout.isatty() and not os.environ.get("NO_COLOR")
BLUE, CYAN, GREEN, RED, YELLOW = 34, 36, 32, 31, 33
END = 500  # characters shown of each end of a long output


class Keyboard:
    """What is typed."""

    @staticmethod
    def typed(line):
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
                bus.say(**event)
            case {"type": "abort" | "exit"}:
                bus.say(**event)
            case _ if line:
                bus.say("error", where="command", message="not a command: " + line[:200])

    @staticmethod
    def edited():
        """Edited as in a shell: up brings back what was typed before, in this session."""
        import readline

        for event in history:
            if event["type"] == "send" and isinstance(event["content"], str):
                readline.add_history(event["content"])
        with suppress(EOFError):
            while True:
                yield input()

    def read(self, loop):
        """In a thread, as it waits: each line, then eof."""
        with suppress(RuntimeError):  # the loop has closed
            with suppress(OSError):  # the terminal has gone
                # raw, so no lock is held at exit
                piped = open(0, "rb", buffering=0, closefd=False)
                for line in self.edited() if TYPING else piped:
                    loop.call_soon_threadsafe(self.typed, line)
            loop.call_soon_threadsafe(bus.say, "eof")


class Screen:
    """What is shown."""

    def __init__(self):
        self.fresh = True  # the cursor is at the start of a line
        self.agent = False  # the last thing shown was the agent's

    @staticmethod
    def tag(label, color):
        return (f"\033[1;{color}m{label}\033[0m" if COLOR else label) + " "

    def line(self, event) -> str:
        match event:
            case {"type": "hello", "session": session}:
                return self.tag("session", GREEN) + session + "\n"
            case {"type": "send", "content": content} if not TYPING:
                said = " ".join(b.get("text", f"[{b['type']}]") for b in Message.blocks(content))
                return self.tag("you", BLUE) + said + "\n"
            case {"type": "tool_start", "input": input}:
                return self.tag("bash", GREEN) + input["command"] + "\n"
            case {"type": "job", "input": input}:
                return self.tag("background", GREEN) + input["command"] + "\n"
            case {"type": "block", "name": name, "input": input, "block": block}:
                status, _, out = block["content"][0]["text"].partition("\n")
                status, out = status.strip("[]"), out.removesuffix("\n")
                ended = self.tag(status, GREEN if status == "exit 0" else RED)
                ended += f"{input.get('command') or name}\n"
                if not out:
                    return ended
                if (more := len(out) - 2 * END) > 0:
                    out = f"{out[:END]}\n… {more} more characters …\n{out[-END:]}"
                return ended + self.tag("output", GREEN) + out.replace("\n", "\n       ") + "\n"
            case {"type": "thinking"}:
                return self.tag("thinking", CYAN) + "\n"
            case {"type": "turn_end", "stop": "aborted" | "max_tokens" | "refusal" as stop}:
                return self.tag("stopped", YELLOW) + (stop if stop != "aborted" else "") + "\n"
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


async def serve():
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
    threading.Thread(target=Keyboard().read, args=[loop], daemon=True).start()
    async with bus.workers:
        agent = Agent()
        await bus.run(Screen().show, agent.hear)
        sys.exit(status or int(agent.failed))  # which cancels the workers that are left


def main():
    was = termios.tcgetattr(0) if TYPING else None
    try:
        asyncio.run(serve())
    finally:
        if was:  # we may end while a line is being edited
            termios.tcsetattr(0, termios.TCSANOW, was)


if __name__ == "__main__":
    main()
