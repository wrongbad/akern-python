"""The system prompt: how to work here, where and when it is, and the project's
AGENTS.md (or CLAUDE.md) files, from the repository's root down to here."""

import platform
import shlex
import sys
from datetime import date
from pathlib import Path

from .session import Session

GUIDE = """\
# akern

You run in akern, an agent kernel: it sends you this conversation, runs the
commands you ask for, and tells you what happens. How you go about a task, and
what you keep in your context, is yours to decide.

Calls in one reply run at the same time. One still running when its `wait` runs
out, or when a message arrives, goes on as a job: you are told where its output
goes and how to stop it, and you go on. Its result comes later, as a message,
and wakes you if you have ended your turn. People can write to you at any time;
you read them at your next step.

Your context is {context}, one JSON message per line. Edit it like any file, to
drop, shorten or rewrite what you no longer need: it is sent as it is each
turn, once your last reply and what came of it are added. (So an edit that runs
on as a job writes over what was added meanwhile.) Results end with its size as
of that reply. A version that is rejected is undone, and you are told. What each
call printed stays in {calls}/ID.out, by its tool_use id.

Before anything hard to undo or seen by others, unless you were asked to do
exactly that, stop and ask: end your turn with the question. That covers
deleting what you did not create, `git reset --hard`, `git clean`, force
pushes, any push, deploys and sending messages."""


def system_prompt(session: Session, here: Path | None = None) -> str:
    here = here or Path.cwd()
    akern = shlex.join([sys.executable, "-m", "akern"])
    parts = [
        GUIDE.replace("{context}", str(session.context)).replace("{calls}", str(session.dir / "calls")),
        f'`echo "a task" | {akern}` runs another agent like you, with none of your\n'
        "context; what it says is its result.",
    ]
    repo = next((d for d in [here, *here.parents] if (d / ".git").exists()), None)
    parts.append("\n".join([
        f"Your working directory is {here}.",
        *([f"It is in the git repository {repo}."] if repo else []),
        f"Today's date is {date.today()}.",
        f"The system is {platform.system()} {platform.release()}.",
    ]))
    dirs = [d for d in reversed([here, *here.parents]) if d.is_relative_to(repo)] if repo else [here]
    for d in dirs:
        file = d / "AGENTS.md" if (d / "AGENTS.md").is_file() else d / "CLAUDE.md"
        if file.is_file() and (text := file.read_text().strip()):
            parts.append(f"# {file}\n\n{text}")
    return "\n\n".join(parts) + "\n"
