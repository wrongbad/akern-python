"""The model: it talks. On continue it starts a turn: it asks the provider, with
the context (context.py), in a worker, so it keeps listening, and can stop the
turn on preempt. It knows nothing of tools; it only keeps the conversation.
"""

import asyncio
from collections.abc import AsyncIterator

from . import providers
from .context import Context
from .events import (
    ChatMessage, Continue, Error, Event, Message, Preempt, Request, Result, Reverted, RunStart,
    System, Text, TextDelta, ToolResult, ToolUse, TurnEnd, TurnStart, assistant,
)
from .kernel import Bus
from .prompt import system_prompt
from .session import Session
from .tools import shell


async def model(bus: Bus, session: Session) -> AsyncIterator[Event]:
    context = Context(session)
    system = system_prompt(session)  # made once, at the start
    yield System(content=system)
    run = turn = 0
    talking: asyncio.Task | None = None  # the turn in flight
    async for event in bus:
        match event:
            case RunStart(run=run):
                turn = 0
            case Message(message=message):
                context.add(message)
            case Continue():
                turn += 1
                yield TurnStart(run=run, turn=turn)
                talking = bus.spawn(relay(ask(session, context, system), run, turn))
            case Preempt() if talking:
                talking.cancel()
            case TurnEnd():
                talking = None
    if talking:
        talking.cancel()


async def ask(session: Session, context: Context, system: str) -> AsyncIterator[Event]:
    """The provider's turn, on the context as it now is. If that is rejected, the
    context goes back, and the model is told; if nothing changes, the run ends."""
    try:
        request = Request(model=session.model, effort=session.effort, session=str(session.path), system=system,
                          messages=answered(context.take()), tools=[shell(session.shell)])
        session.request.write_text(request.dump())
        async for event in providers.stream(session.provider, request):
            context.accepted()
            yield event
    except providers.ProviderError as e:
        if e.rejected and context.back():
            yield Reverted(message=f"your context was rejected: {e}. It is back to the last that was not, with what "
                                   f"came since, long texts cut and images left out. What was rejected is in {context.rejected}")
        raise


async def relay(stream: AsyncIterator[Event], run: int, turn: int) -> AsyncIterator[Event]:
    """Worker: a provider's turn onto the bus. What it streams, as it comes; then
    its result, as the turn's assistant message and turn_end. Stopped, the turn
    ends aborted, with the text it had so far, and never with its calls."""
    said: list[str] = []
    try:
        result = None
        async for event in stream:
            match event:
                case Result():
                    result = event
                case TextDelta(text=text):
                    said.append(text)
                    yield event
                case _:
                    yield event
        if result is None:
            raise providers.ProviderError("the provider ended without a result")
    except asyncio.CancelledError:
        text = "".join(said)
        result = Result(stop="aborted", message=assistant(Text(text=text)) if text else assistant())
    except Exception as e:
        yield Error(where="provider", message=str(e) or type(e).__name__)
        result = Result(stop="error", message=assistant())
    content = [b for b in result.message.content if result.stop == "tool_use" or not isinstance(b, ToolUse)]
    if content:
        yield Message(source="assistant", run=run, turn=turn, message=assistant(*content))
    yield TurnEnd(run=run, turn=turn, stop=result.stop, usage=result.usage)


INTERRUPTED = "[interrupted: its result is not here]"


def answered(messages: list[ChatMessage]) -> list[ChatMessage]:
    """The conversation, with every tool_use answered in the message after it,
    as every model's API requires. One whose session ended while it ran, or whose
    result was edited away, is answered here, as interrupted."""
    def interrupted(ids: list[str]) -> list[ToolResult]:
        return [ToolResult(tool_use_id=id, content=[Text(text=INTERRUPTED)]) for id in ids]

    out: list[ChatMessage] = []
    unanswered: list[str] = []
    for message in messages:
        if message.role == "user":
            have = {b.tool_use_id for b in message.content if isinstance(b, ToolResult)}
            missing = [id for id in unanswered if id not in have]
            message = ChatMessage(role="user", content=[*interrupted(missing), *message.content])
        elif unanswered:
            out.append(ChatMessage(role="user", content=interrupted(unanswered)))
        out.append(message)
        unanswered = [use.id for use in message.tool_uses]
    if unanswered:
        out.append(ChatMessage(role="user", content=interrupted(unanswered)))
    return out
