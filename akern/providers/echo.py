"""echo: a provider with no model behind it, to try the kernel without a key.
It answers the last user message:

    hi                      streams "echo: hi", a word at a time
    !ls; date               asks for two shell calls
    !@shell {"command":"sleep 5; echo up","wait":0}   one call, its input as given
    (a tool result)         "The tool said: <its first line>"
"""

import asyncio
import json
import re
import uuid
from collections.abc import AsyncIterator

from ..events import Event, Request, Result, Text, TextDelta, ToolResult, ToolUse, Usage, assistant


async def stream(request: Request) -> AsyncIterator[Event]:
    last = request.messages[-1].content
    texts = [b.text for b in last if isinstance(b, Text)]
    text = texts[-1] if texts else ""
    results = [b.text for b in last if isinstance(b, ToolResult)]

    if text.startswith("!"):
        yield Result(stop="tool_use", message=assistant(*calls(text[1:])), usage=Usage())
        return

    reply = f"The tool said: {results[0].split('\n')[0]}" if results else f"echo: {text}"
    said = ""
    for word in reply.split():
        yield TextDelta(text=word + " ")
        said += word + " "
        await asyncio.sleep(0.15)
    yield Result(stop="end_turn", message=assistant(Text(text=said)), usage=Usage())


def calls(text: str) -> list[ToolUse]:
    """`@NAME {input}` is one call; otherwise each ;-separated command is a shell call."""
    batch = uuid.uuid4().hex[:8]
    commands = [text] if text.startswith("@") else [part.lstrip(" ") for part in text.split(";")]
    uses = []
    for n, command in enumerate(commands, 1):
        if named := re.match(r"@(\S+)\s*(.*)$", command, re.DOTALL):
            name, input = named[1], json.loads(named[2] or "{}")
        else:
            name, input = "shell", {"command": command}
        uses.append(ToolUse(id=f"tu_{batch}_{n}", name=name, input=input))
    return uses
