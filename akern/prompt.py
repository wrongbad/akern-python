"""The system prompt, and the tool: all that the model is told."""

import platform
import sys
from collections.abc import Iterator
from datetime import date
from pathlib import Path

PROMPT = """\
Agent harness: {readme}
That covers self-modification to customize behavior or add features as needed.
`echo "a task" | {akern}` runs a subagent. It prints its session path first:
`echo "more" | {akern} SESSION` goes on with it.

Session context: {context}
That is appended during normal operation - and you can edit directly to prune
and compact (there is no auto-compaction)

Calls in one reply run at the same time. One still running when its `wait` runs
out, or when a message arrives, goes on as a job: you are told where its output
goes and its process group ID. To stop it, run `kill -- -PID`. Its result comes
later, as a message, and wakes you if you have ended your turn. People can write
to you at any time; you read them at your next step.

Before anything hard to undo or seen by others, unless you were asked to do
exactly that, stop and ask: end your turn with the question.

Working directory: {here}
Git repository: {repo}
Date: {date}
System: {system}
{notes}"""


def notes(here: Path, top: Path) -> Iterator[str]:
    """The project's AGENTS.md (or CLAUDE.md) files, from the top down to here."""
    for d in reversed([here, *here.parents]):
        file = d / "AGENTS.md" if (d / "AGENTS.md").is_file() else d / "CLAUDE.md"
        if d.is_relative_to(top) and file.is_file() and (text := file.read_text().strip()):
            yield f"\n# {file}\n\n{text}\n"


def system_prompt(context: Path, here: Path | None = None) -> str:
    here = here or Path.cwd()
    repo = next((d for d in [here, *here.parents] if (d / ".git").exists()), None)
    return PROMPT.format(
        readme=Path(__file__).resolve().parents[1] / "README.md",
        akern=Path(sys.executable).with_name("akern"),
        context=context,
        here=here,
        repo=repo or "none",
        date=date.today(),
        system=f"{platform.system()} {platform.release()}",
        notes="".join(notes(here, repo or here)),
    )


def shell_tool(program: str) -> dict:
    """The one tool, as the model is told of it."""
    return {
        "name": "shell",
        "description": (
            f"Run a command with {program}, in a fresh shell in the working directory. The "
            "result's first line is [exit N], or [killed] if it was stopped; then stdout "
            "and stderr, together. "
            "If they are an image (PNG, JPEG, GIF or WebP), you see it: cat shot.png"
        ),
        "strict": False,
        "type": "function",
        "parameters": {
            "type": "object",
            "properties": {
                "command": {
                    "type": "string",
                    "description": "The command line, as you would type it.",
                },
                "wait": {
                    "type": "number",
                    "minimum": 0,
                    "description": (
                        "Seconds to wait before it goes on as a job; 0 for at once. "
                        "By default, until it ends."
                    ),
                },
            },
            "required": ["command"],
        },
    }
