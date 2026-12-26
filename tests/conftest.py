"""Helpers: a kernel in a process group of its own, as in a terminal, with
stdin a pipe the test holds; and its session's events, polled."""

import json
import os
import signal
import subprocess
import sys
import time
from collections.abc import Callable
from pathlib import Path

import pytest


def events(path: Path) -> list[dict]:
    """A file's events: its lines that read as JSON objects."""
    out = []
    for line in path.read_text().splitlines() if path.exists() else []:
        try:
            out.append(json.loads(line))
        except ValueError:
            pass
    return out


def of(path: Path, type: str) -> list[dict]:
    return [e for e in events(path) if e.get("type") == type]


def text(value) -> str:
    """A message's, a block's, or a list of blocks' text."""
    if isinstance(value, list):
        return "".join(text(v) for v in value)
    if isinstance(value, dict):
        return value["text"] if value.get("type") == "text" else text(value.get("content", ""))
    return str(value)


def until(condition: Callable[[], bool], seconds: float = 20, why: str = "") -> None:
    deadline = time.monotonic() + seconds
    while not condition():
        if time.monotonic() > deadline:
            raise AssertionError(f"not within {seconds}s: {why}")
        time.sleep(0.05)


def gone(pid: int) -> bool:
    try:
        os.kill(pid, 0)
        return False
    except ProcessLookupError:
        return True


def group_empty(pgid: int) -> bool:
    try:
        os.killpg(pgid, 0)
        return False
    except ProcessLookupError:
        return True
    except PermissionError:  # macOS: only zombies left
        return True


class Badbot:
    def __init__(self, dir: Path, session: str = "s", **env: str):
        self.dir, self.session = dir, dir / session
        self.process = subprocess.Popen(
            [sys.executable, "-m", "badbot", str(self.session)], cwd=dir, start_new_session=True,
            stdin=subprocess.PIPE, stdout=(dir / f"{session}.stdout").open("w"), stderr=subprocess.STDOUT,
            env={**os.environ, "BADBOT_PROVIDER": "echo", "NO_COLOR": "1", "TMPDIR": str(dir / "tmp"), **env},
            text=True)

    def type(self, *lines: str) -> None:
        for line in lines:
            self.process.stdin.write(line + "\n")
        self.process.stdin.flush()

    def events(self) -> list[dict]:
        return events(self.session)

    def of(self, type: str) -> list[dict]:
        return of(self.session, type)

    def wait_for(self, check: Callable[[dict], bool], seconds: float = 20) -> dict:
        found = []

        def seen():
            found[:] = [e for e in self.events() if check(e)]
            if not found and self.process.poll() is not None:
                raise AssertionError(f"the kernel has gone ({self.process.returncode}), and no such event")
            return bool(found)

        until(seen, seconds, "no such event")
        return found[0]

    def finish(self, seconds: float = 10) -> None:
        """Ends stdin: the kernel must exit 0, and leave nothing running."""
        self.process.stdin.close()
        assert self.process.wait(seconds) == 0, f"the kernel exited {self.process.returncode}"
        until(lambda: group_empty(self.process.pid), 4, "the kernel's group is not empty")

    def signal(self, sig: int) -> None:
        os.killpg(self.process.pid, sig)

    def kill(self) -> None:
        if self.process.poll() is None:
            self.signal(signal.SIGKILL)
            self.process.wait()


@pytest.fixture
def badbot(tmp_path):
    (tmp_path / "tmp").mkdir()
    started: list[Badbot] = []

    def start(session: str = "s", **env: str) -> Badbot:
        started.append(bot := Badbot(tmp_path, session, **env))
        return bot

    yield start
    for bot in started:
        bot.kill()


def call(**input) -> str:
    """A line the echo provider turns into one call with this input."""
    return "!@shell " + json.dumps(input)
