"""The system prompt: how to work here, where and when it is, and the project's
AGENTS.md (or CLAUDE.md) files, from the repository's root down to here."""

import platform
import shlex
import sys
from datetime import date
from pathlib import Path

GUIDE = """\
# badbot

You work through badbot, an agent kernel. Your one tool is `shell`: everything
is an ordinary command in it, such as `cat -n f.c`, `grep -rn pattern src`,
`git`, or a project's scripts.

Calls in one reply run at the same time; put calls that depend on each other
in separate replies, or in one command (`make && make test`).

Before anything hard to undo or seen by others, unless you were asked to do
exactly that, stop and ask: end your turn with the question. That covers
deleting what you did not create, `git reset --hard`, `git clean`, force
pushes, any push, deploys and sending messages.

Jobs: a `shell` call becomes a job when its wait runs out, when you set
`"wait": 0`, or when a message arrives first. Its answer names the file its
output goes to; look at it with `tail -n 50`. When there is nothing else to
do, end your turn: the job's result arrives as a message and starts a new
one. Do not poll or sleep."""


def system_prompt(here: Path | None = None) -> str:
    here = here or Path.cwd()
    badbot = shlex.join([sys.executable, "-m", "badbot"])
    parts = [
        GUIDE,
        f'A subagent is a job too: `echo "its task" | {badbot}`\n'
        'with `"wait": 0` runs another agent like you, beside you; what it says is its\n'
        "result. Give it a task that stands alone, and go on with your own.",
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
