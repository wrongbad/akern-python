"""akern [SESSION]: an agent. Resumes SESSION if it exists; starts a new one if none.

    AKERN_PROVIDER  openai (if unset), anthropic, claude, or echo (no key needed)
    AKERN_MODEL     the model; the provider's default if unset
    AKERN_EFFORT    how hard it thinks: low, medium, high...; likewise
    AKERN_SHELL     what runs its commands; bash if unset

Type, and it answers; type again while it works, and it reads you at its next
step. A line starting with { is a command: {"type":"abort"}, say. Ctrl-D ends
once it is done; Ctrl-C at once, and the session goes on when run again, with
other settings if you like. Exits 1 if its last run ended in an error.
"""

import asyncio
import os
import signal
import sys
import termios
from contextlib import contextmanager
from functools import partial
from pathlib import Path

from .events import Exit
from .inbox import Inbox
from .input import typed
from .kernel import Kernel
from .model import model
from .session import Session
from .show import Show
from .tools import tools


async def serve(session: Session) -> int:
    """Runs the kernel on the session until it exits; returns the exit status."""
    status = 0
    with session.path.open("a") as log:
        kernel = Kernel(log)

        def interrupted(sig: signal.Signals):  # a signal is an exit like any other; twice, at once
            nonlocal status
            if kernel.closed:
                os._exit(128 + sig)
            status = 128 + sig
            kernel.say(Exit())

        loop = asyncio.get_running_loop()
        for sig in signal.SIGINT, signal.SIGTERM, signal.SIGHUP:
            loop.add_signal_handler(sig, interrupted, sig)

        show = Show(sys.stdout, color=sys.stdout.isatty() and not os.environ.get("NO_COLOR"),
                    typing=sys.stdin.isatty())
        inbox = Inbox(session)
        actors = [inbox, partial(model, session=session), partial(tools, session=session), show]
        await kernel.run(actors, head=typed(session))
    return status or int(inbox.failed)


@contextmanager
def terminal():
    """Leaves the terminal as it was: we may end while a line is being edited."""
    was = termios.tcgetattr(0) if sys.stdin.isatty() else None
    try:
        yield
    finally:
        if was:
            termios.tcsetattr(0, termios.TCSANOW, was)


def main() -> None:
    if any(arg in ("-h", "--help") for arg in sys.argv[1:]):
        print(__doc__.strip())
        return
    settings = dict(provider=os.environ.get("AKERN_PROVIDER") or "openai", model=os.environ.get("AKERN_MODEL", ""),
                    effort=os.environ.get("AKERN_EFFORT", ""), shell=os.environ.get("AKERN_SHELL") or "bash")
    session = Session(Path(sys.argv[1]), **settings) if sys.argv[1:] else Session.new(**settings)
    with terminal():
        sys.exit(asyncio.run(serve(session)))


if __name__ == "__main__":
    main()
