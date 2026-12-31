import asyncio
import json
import threading
from contextlib import suppress


def read_lines(receive):
    """Daemon reader supports redirected files as well as pipes and terminals."""
    loop = asyncio.get_running_loop()

    def read():
        with suppress(RuntimeError):
            try:
                with open(0, "rb", buffering=0, closefd=False) as source:
                    for line in source:
                        loop.call_soon_threadsafe(receive, line.decode(errors="replace").rstrip("\r\n"))
            finally:
                loop.call_soon_threadsafe(receive, None)

    threading.Thread(target=read, daemon=True).start()


def json_line(event):
    print(json.dumps(event, ensure_ascii=True, separators=(",", ":"), allow_nan=False), flush=True)
