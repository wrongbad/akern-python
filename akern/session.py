"""A session: the file that holds every event, and the directory beside it.

The file is the state. Resuming is reading it again: the inbox counts its runs,
and the context, if its own file is gone, is every message in it.

    S              every event, one per line
    S.d/context.jsonl  the context: every message the model is sent, its to edit (context.py)
    S.d/request.json   the last request a provider was asked
    S.d/calls/ID.out   a call's stdout and stderr, all of it
    S.d/calls/ID.pid   its process group, while it runs
"""

import os
import re
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

from .events import Event


@dataclass
class Session:
    path: Path
    provider: str = "openai"
    model: str = ""
    history: list[Event] = field(init=False)  # what the file held when we started

    def __post_init__(self):
        self.path = Path(self.path).absolute()
        self.dir = Path(f"{self.path}.d")
        (self.dir / "calls").mkdir(parents=True, exist_ok=True)
        self.history = list(read(self.path))

    @classmethod
    def new(cls, **kwargs) -> "Session":
        fd, path = tempfile.mkstemp(prefix="akern-session-")
        os.close(fd)
        return cls(Path(path), **kwargs)

    def output(self, call: str) -> Path:
        """Where a call's output goes. An id comes from a model: anything but
        letters, digits, _ and - becomes _."""
        return self.dir / "calls" / f"{re.sub(r'[^A-Za-z0-9_-]', '_', call)}.out"

    def pid(self, call: str) -> Path:
        return self.output(call).with_suffix(".pid")

    @property
    def context(self) -> Path:
        return self.dir / "context.jsonl"

    @property
    def request(self) -> Path:
        return self.dir / "request.json"


def read(path: Path):
    """The events of a session file; a line that is not one is skipped."""
    if not path.exists():
        return
    for line in path.read_text().split("\n"):  # not splitlines: JSON may hold a U+2028
        try:
            yield Event.parse(line)
        except ValueError:
            continue
