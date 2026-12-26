"""badbot [SESSION]: an agent. Resumes SESSION if it exists; starts a new one if none.

    BADBOT_PROVIDER  NAME runs providers/NAME.py; openai if unset (echo: no key needed)
    BADBOT_MODEL     the model the provider asks for

Type, and it answers; type again while it works, and it reads you at its next
step. A line starting with { is a command: {"type":"abort"}, say. Ctrl-D ends
once it is done; Ctrl-C at once, and the session goes on when run again.
"""

import asyncio
import os
import signal
import sys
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
        actors = [Inbox(session), partial(model, session=session), partial(tools, session=session), show]
        await kernel.run(actors, head=typed(session))
    return status


def main() -> None:
    if any(arg in ("-h", "--help") for arg in sys.argv[1:]):
        print(__doc__.strip())
        return
    settings = dict(provider=os.environ.get("BADBOT_PROVIDER") or "openai",
                    model=os.environ.get("BADBOT_MODEL", ""))
    session = Session(Path(sys.argv[1]), **settings) if sys.argv[1:] else Session.new(**settings)
    sys.exit(asyncio.run(serve(session)))


if __name__ == "__main__":
    main()
