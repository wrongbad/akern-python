"""Run an agent. Plain lines send text. --json exchanges newline-delimited events."""

import argparse
import asyncio
import json
import os
import signal
import sys
from contextlib import suppress

from .interface import Agent, session_path
from .stdio import json_line, read_lines


class Plain:
    def __init__(self):
        self.partial = False

    def __call__(self, event):
        if event["type"] == "text_delta":
            print(event["text"], end="", flush=True)
            self.partial = not event["text"].endswith("\n")
        elif event["type"] in ("turn_end", "exit") and self.partial:
            print(flush=True)
            self.partial = False
        elif event["type"] == "hello":
            print("session", event["session"], file=sys.stderr)
            print("model", event["model"] or "not set (AKERN_MODEL)", file=sys.stderr)
        elif event["type"] in ("error", "retry"):
            print(event["type"], event["message"], file=sys.stderr)
        elif event["type"] == "tool_start":
            print("bash", event["input"]["command"], file=sys.stderr)


def plain_command(line):
    # Keep existing scripts that steer or cancel via the original text CLI.
    if line.startswith("{"):
        with suppress(ValueError):
            command = json.loads(line)
            if isinstance(command, dict) and command.get("type") in ("send", "abort", "exit"):
                return command
    return {"type": "send", "content": line}


async def serve(path, machine):
    core = Agent(path)
    emit = json_line if machine else Plain()
    status = 0

    def receive(line):
        nonlocal status
        try:
            if line is None:
                if not core.closed:
                    core.submit({"type": "eof"})
            elif line:
                if machine:
                    core.submit(json.loads(line))
                else:
                    core.submit(plain_command(line))
        except ValueError as exc:
            status = 1
            emit(dict(type="error", where="command", message=str(exc)))

    def interrupt(sig):
        nonlocal status
        if status >= 128:
            os._exit(status)
        status = 128 + sig
        core.submit({"type": "exit"})

    loop = asyncio.get_running_loop()
    for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
        loop.add_signal_handler(sig, interrupt, sig)
    read_lines(receive)
    code = await core.serve(emit)
    return status or code


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", action="store_true", help="JSONL commands and events")
    parser.add_argument("session", nargs="?")
    args = parser.parse_args()
    return asyncio.run(serve(session_path(args.session), args.json))


if __name__ == "__main__":
    sys.exit(main())
