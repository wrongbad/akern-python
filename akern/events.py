"""Events: everything that happens in a session.

An event is a JSON object whose first key is `type`. They are kept one per line
in the session file, and every actor hears every one of them, in one order.
Each is a pydantic model, so it reads and writes itself as JSON; an event of a
type no one here knows is read as a plain `Event`, kept, and passed on.
"""

import json
from typing import Annotated, Any, ClassVar, Literal

from pydantic import (
    BaseModel, BeforeValidator, ConfigDict, Discriminator, Tag, TypeAdapter, ValidationError,
)


class Model(BaseModel):
    model_config = ConfigDict(extra="allow")  # what we do not know, we keep

    def dump(self) -> str:
        return self.model_dump_json(exclude_none=True)


# ---------------------------------------------------------------- content


class Text(Model):
    type: Literal["text"] = "text"
    text: str


def _blocks(content: Any) -> Any:
    """Content may be a plain string, as APIs allow, and as one writes by hand."""
    return [Text(text=content)] if isinstance(content, str) else content


class ToolUse(Model):
    type: Literal["tool_use"] = "tool_use"
    id: str
    name: str
    input: dict[str, Any] = {}


class Base64(Model):
    type: Literal["base64"]
    media_type: str
    data: str


class Url(Model):
    type: Literal["url"]
    url: str


class Image(Model):
    type: Literal["image"] = "image"
    source: Annotated[Base64 | Url, Discriminator("type")]

    @property
    def url(self) -> str:
        source = self.source
        return source.url if isinstance(source, Url) else f"data:{source.media_type};base64,{source.data}"


class ToolResult(Model):
    type: Literal["tool_result"] = "tool_result"
    tool_use_id: str
    content: Annotated[list[Annotated[Text | Image, Discriminator("type")]], BeforeValidator(_blocks)]
    is_error: bool = False
    name: str | None = None  # the tool,
    status: str | None = None  # how it ended: "exit 0", "killed", "not run"
    ran: float | None = None  # and for how many seconds

    @property
    def text(self) -> str:
        return "\n".join(b.text for b in self.content if isinstance(b, Text))

    @property
    def images(self) -> list[Image]:
        return [b for b in self.content if isinstance(b, Image)]


class OtherBlock(Model):
    """A block of any other type: kept, never looked at."""

    type: str


def _block_type(block: Any) -> str:
    kind = block.get("type") if isinstance(block, dict) else getattr(block, "type", None)
    return kind if kind in ("text", "tool_use", "tool_result", "image") else "other"


ContentBlock = Annotated[
    Annotated[Text, Tag("text")]
    | Annotated[ToolUse, Tag("tool_use")]
    | Annotated[ToolResult, Tag("tool_result")]
    | Annotated[Image, Tag("image")]
    | Annotated[OtherBlock, Tag("other")],
    Discriminator(_block_type),
]


class ChatMessage(Model):
    role: Literal["user", "assistant"]
    content: Annotated[list[ContentBlock], BeforeValidator(_blocks)]

    @property
    def tool_uses(self) -> list[ToolUse]:
        return [b for b in self.content if isinstance(b, ToolUse)]


class Usage(Model):
    input: int = 0
    output: int = 0
    cache_read: int = 0
    cache_write: int = 0

    @property
    def total(self) -> int:
        return self.input + self.output + self.cache_read + self.cache_write


# ---------------------------------------------------------------- events


class Event(Model):
    type: str
    kinds: ClassVar[dict[str, type["Event"]]] = {}

    @classmethod
    def __pydantic_init_subclass__(cls, **kwargs: Any) -> None:
        Event.kinds[cls.model_fields["type"].default] = cls

    @staticmethod
    def parse(line: str | dict) -> "Event":
        """An event from its JSON, as the class its type names, if we know it."""
        data = json.loads(line) if isinstance(line, str) else line
        return Event.kinds.get(data.get("type"), Event).model_validate(data)


# From outside: what is typed, or sent as a command.


class Hello(Event):
    type: Literal["hello"] = "hello"
    session: str
    provider: str
    model: str


class Send(Event):
    type: Literal["send"] = "send"
    content: str | list[Any] | None = None
    when: Literal["turn", "now"] = "turn"

    def blocks(self) -> list[ContentBlock]:
        """What it sends: a string is a text block; of a list, each object with a type."""
        match self.content:
            case str() as text if text:
                return [Text(text=text)]
            case list() as items:
                return [block for item in items if (block := as_block(item))]
        return []


def as_block(item: Any) -> ContentBlock | None:
    """An object with a type, as a content block; anything else, None."""
    if not (isinstance(item, dict) and isinstance(item.get("type"), str)):
        return None
    try:
        return TypeAdapter(ContentBlock).validate_python(item)
    except ValidationError:
        return None


class Abort(Event):
    type: Literal["abort"] = "abort"
    jobs: bool = False  # kill the jobs too: their results are dropped


class Eof(Event):
    type: Literal["eof"] = "eof"


class Exit(Event):
    type: Literal["exit"] = "exit"


class Error(Event):
    type: Literal["error"] = "error"
    where: str
    message: str


# The inbox: when things go into the conversation, and when the model talks.


class Queued(Event):
    type: Literal["queued"] = "queued"
    when: str
    n: int  # blocks waiting


class Returned(Event):
    type: Literal["returned"] = "returned"
    content: list[ContentBlock]  # what was sent, and an abort handed back


class RunStart(Event):
    type: Literal["run_start"] = "run_start"
    run: int


class Message(Event):
    type: Literal["message"] = "message"
    source: str  # "assistant"; or "inbox", "results", "results+inbox"
    run: int
    turn: int | None = None
    message: ChatMessage


class Continue(Event):
    type: Literal["continue"] = "continue"


class Preempt(Event):
    type: Literal["preempt"] = "preempt"


class Cancel(Event):
    type: Literal["cancel"] = "cancel"
    call: str


class RunEnd(Event):
    type: Literal["run_end"] = "run_end"
    run: int
    reason: Literal["done", "aborted", "error"]


class Settled(Event):
    type: Literal["settled"] = "settled"


# The model.


class System(Event):
    """The system prompt, as this start of akern made it: what every request has."""

    type: Literal["system"] = "system"
    content: str


class TurnStart(Event):
    type: Literal["turn_start"] = "turn_start"
    run: int
    turn: int


class Thinking(Event):
    """The model has started to think; what it thinks is not shown."""

    type: Literal["thinking"] = "thinking"


class TextDelta(Event):
    type: Literal["text_delta"] = "text_delta"
    text: str


class TurnEnd(Event):
    type: Literal["turn_end"] = "turn_end"
    run: int
    turn: int
    stop: str  # "end_turn", "tool_use", "max_tokens", "aborted", "error", ...
    usage: Usage | None = None


class Reverted(Event):
    """What was sent was rejected, and the context went back; the model is told."""

    type: Literal["reverted"] = "reverted"
    message: str


# The tools.


class ToolStart(Event):
    type: Literal["tool_start"] = "tool_start"
    call: str
    name: str
    input: dict[str, Any]
    pid: int | None = None  # its process group; none if it is not run


class Job(Event):
    type: Literal["job"] = "job"
    call: str


class Block(Event):
    type: Literal["block"] = "block"
    call: str
    block: ToolResult


# ---------------------------------------------------------------- providers
# A provider is asked a Request, and streams events to show, then its Result.


class Request(Model):
    model: str  # "": the provider's default
    effort: str  # likewise
    session: str
    system: str
    messages: list[ChatMessage]
    tools: list[dict[str, Any]]


class Result(Event):
    type: Literal["result"] = "result"
    stop: str
    message: ChatMessage
    usage: Usage | None = None


def assistant(*content: ContentBlock) -> ChatMessage:
    return ChatMessage(role="assistant", content=list(content))


def user(*content: ContentBlock) -> ChatMessage:
    return ChatMessage(role="user", content=list(content))
