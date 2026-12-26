"""The context: what the model is sent, as a file it can edit.

S.d/context.jsonl holds one message per line. Each turn, what is new is added
to its end, and all of it is sent, as it then is: so an edit, by a command like
any other, is what the model remembers from then on. The session file still has
every message.

What is new is added only as a turn starts, so a message is always sent at
least once, whatever a command does to the file meanwhile.

A request can be rejected: a bad edit, or more than fits. Then the context goes
back to the last that was not, with what came since, its long texts cut and its images left out.
"""

from pathlib import Path

from pydantic import ValidationError

from .events import ChatMessage, Continue, Image, Message, Text, ToolResult
from .providers import ProviderError
from .session import Session

CUT = 1000  # characters kept of a long text, when its request was rejected


class Context:
    def __init__(self, session: Session):
        self.session, self.path = session, session.context
        self.rejected = Path(f"{self.path}.rejected")
        messages = [e.message for e in session.history if isinstance(e, Message)]
        # Resuming: the file as the model left it, and what came after the last
        # turn started; without the file, every message in the session.
        starts = [n for n, e in enumerate(session.history) if isinstance(e, Continue)]
        late = session.history[starts[-1]:] if starts and self.path.exists() else session.history
        self.new = [e.message for e in late if isinstance(e, Message)]  # not in the file yet
        self.good: list[ChatMessage] = []  # the last context a provider took,
        self.since = messages  # and every message after it
        self.sent: list[ChatMessage] | None = None  # the last one sent; None: it did not read

    def add(self, message: ChatMessage) -> None:
        self.new.append(message)
        self.since.append(message)

    def take(self) -> list[ChatMessage]:
        """The messages to send now: the file, with what is new at its end."""
        self.sent = None
        old = self.path.read_bytes() if self.path.exists() else b""
        with self.path.open("ab") as file:
            if old and not old.endswith(b"\n"):
                file.write(b"\n")
            file.write(lines(self.new))
        self.new = []
        self.sent = parse(self.path.read_bytes())
        return list(self.sent)

    def accepted(self) -> None:
        """The provider took what was sent."""
        self.good, self.since = self.sent or [], list(self.new)

    def back(self) -> bool:
        """What was sent was rejected: goes back, if there is anything to go
        back to; what was rejected is kept beside the file."""
        since = [self.cut(message) for message in self.since]
        if self.sent is not None and lines(self.sent) == lines(self.good + since):
            return False
        self.path.replace(self.rejected)
        self.path.write_bytes(lines(self.good + since))
        self.since, self.new = since, []
        return True

    def cut(self, message: ChatMessage) -> ChatMessage:
        """A message that came since, made small. It may be why the request was
        rejected (a huge log, a bad image), so sent again as it was, it would be
        rejected again. Long texts are cut and images left out, each with a note
        of the file that has all of it."""
        def short(block, whole):
            if isinstance(block, Image):
                return Text(text=f"[an image, left out: it is in {whole}]")
            if isinstance(block, Text) and len(block.text) > 2 * CUT:
                return Text(text=f"{block.text[:CUT]}\n[cut: {len(block.text)} characters, all of them in {whole}]")
            if isinstance(block, ToolResult):
                output = self.session.output(block.tool_use_id)
                return block.model_copy(update={"content": [short(b, output) for b in block.content]})
            return block
        return message.model_copy(update={"content": [short(b, self.rejected) for b in message.content]})


def lines(messages: list[ChatMessage]) -> bytes:
    return "".join(message.dump() + "\n" for message in messages).encode()


def parse(data: bytes) -> list[ChatMessage]:
    messages = []
    for n, line in enumerate(data.split(b"\n"), 1):
        if line.strip():
            try:
                messages.append(ChatMessage.model_validate_json(line))
            except ValidationError as e:
                why = e.errors()[0]
                at = ".".join(map(str, why["loc"]))
                raise ProviderError(f"context.jsonl, line {n}: {at + ': ' if at else ''}{why['msg']}",
                                    rejected=True) from None
    return messages
