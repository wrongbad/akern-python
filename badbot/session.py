"""A session: the file that holds every event, and the directory beside it.

The file is the state. Resuming is reading it again: the inbox counts its runs,
the model takes its messages as the conversation so far. Nothing else is kept.

    S              every event, one per line
    S.d/request.json   the last request a provider was asked
    S.d/calls/ID.out   a call's stdout and stderr, all of it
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
        fd, path = tempfile.mkstemp(prefix="badbot-session-")
        os.close(fd)
        return cls(Path(path), **kwargs)

    def output(self, call: str) -> Path:
        """Where a call's output goes. An id comes from a model: anything but
        letters, digits, _ and - becomes _."""
        return self.dir / "calls" / f"{re.sub(r'[^A-Za-z0-9_-]', '_', call)}.out"

    @property
    def request(self) -> Path:
        return self.dir / "request.json"


def read(path: Path):
    """The events of a session file; a line that is not one is skipped."""
    if not path.exists():
        return
    for line in path.read_text().splitlines():
        try:
            yield Event.parse(line)
        except ValueError:
            continue
