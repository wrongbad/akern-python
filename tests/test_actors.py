"""Actors alone. An actor is an async generator over the events it hears, so a
test can hand it events one at a time and look at what it says."""

import asyncio
import io
import time
from pathlib import Path

from akern.events import (
    Abort, Block, Cancel, Continue, Eof, Event, Exit, Job, Message, Preempt, Queued,
    Returned, Reverted, RunEnd, Send, Text, ToolResult, ToolUse, TurnEnd, Usage, assistant, user,
)
from akern.inbox import Inbox
from akern.kernel import Kernel
from akern.model import INTERRUPTED, answered
from akern.session import Session
from akern.tools import tools


class Alone:
    """An actor with no kernel: what it hears comes from the test."""

    def __init__(self, actor):
        self.heard: asyncio.Queue[Event | None] = asyncio.Queue()
        self.said: list[Event] = []
        self.task = asyncio.create_task(self.run(actor))

    async def run(self, actor):
        async for event in actor(self.bus()):
            self.said.append(event)

    async def bus(self):
        while event := await self.heard.get():
            yield event

    async def hear(self, *events: Event) -> list[Event]:
        """What the actor says, having heard these."""
        before = len(self.said)
        for event in events:
            self.heard.put_nowait(event)
        while not self.heard.empty():
            await asyncio.sleep(0)
        for _ in range(5):
            await asyncio.sleep(0)
        return self.said[before:]


def types(events: list[Event]) -> list[str]:
    return [e.type for e in events]


def calls(*ids: str) -> Message:
    return Message(source="assistant", run=1, turn=1,
                   message=assistant(*[ToolUse(id=id, name="shell", input={"command": "true"}) for id in ids]))


def result(id: str, text: str = "[exit 0]\n") -> Block:
    return Block(call=id, block=ToolResult(tool_use_id=id, content=[Text(text=text)], status="exit 0"))


def test_inbox_a_run(tmp_path):
    async def go():
        inbox = Alone(Inbox(Session(tmp_path / "s")))
        said = await inbox.hear(Send(content="hi"))
        assert types(said) == ["queued", "run_start", "message", "continue"]
        assert said[2].message == user(Text(text="hi")) and said[2].source == "inbox"
        assert types(await inbox.hear(TurnEnd(run=1, turn=1, stop="end_turn"))) == ["run_end", "settled"]
        assert types(await inbox.hear(Eof())) == ["exit"]
    asyncio.run(go())


def test_inbox_preempt_and_barge(tmp_path):
    async def go():
        inbox = Alone(Inbox(Session(tmp_path / "s")))
        await inbox.hear(Send(content="go"))
        # a "now" send while the model talks stops it; a plain one waits
        assert await inbox.hear(Send(content="now!", when="now")) == [Queued(when="now", n=1), Preempt()]
        said = await inbox.hear(calls("slow", "fast"), result("fast"), TurnEnd(run=1, turn=1, stop="tool_use"))
        assert types(said) == ["job", "message", "continue"], "a message does not wait for a call"
        assert said[0] == Job(call="slow")
        slow, fast, now = said[1].message.content
        assert said[1].source == "results+inbox"
        assert await inbox.hear(Job(call="slow")) == [], "it comes round again, and is nothing new"
        assert slow.tool_use_id == "slow" and slow.text.startswith("[a job now")
        assert fast.tool_use_id == "fast" and now == Text(text="now!")
        # the model ends; the job ends: its result wakes the model, in the same run
        assert types(await inbox.hear(TurnEnd(run=1, turn=2, stop="end_turn"))) == ["run_end"]
        said = await inbox.hear(result("slow", "[exit 0]\nlate"))
        assert types(said) == ["run_start", "message", "continue"]
        assert said[1].message.content == [Text(text="[the job slow has ended] [exit 0]\nlate")]
    asyncio.run(go())


def test_inbox_meter(tmp_path):
    """A turn's results end with how full the context is, once, if the provider says."""
    async def go(usage):
        inbox = Alone(Inbox(Session(tmp_path / "s")))
        await inbox.hear(Send(content="go"))
        one, two = result("one", "1"), result("two", "2")
        said = await inbox.hear(calls("one", "two"), TurnEnd(run=1, turn=1, stop="tool_use", usage=usage), one, two)
        assert two.block.content == [Text(text="2")], "the event itself was changed"
        return [r.text for r in said[0].message.content]
    usage = Usage(input=10, output=5, cache_read=100, cache_write=20)
    assert asyncio.run(go(usage)) == ["1", "2\n[context: 135 tokens]"]
    assert asyncio.run(go(None)) == ["1", "2"]


def test_inbox_reverted(tmp_path):
    """The context went back: the model is told, in the same run."""
    async def go():
        inbox = Alone(Inbox(Session(tmp_path / "s")))
        await inbox.hear(Send(content="go"))
        said = await inbox.hear(Reverted(message="it went back"), TurnEnd(run=1, turn=1, stop="error"))
        assert types(said) == ["message", "continue"]
        assert said[0].message == user(Text(text="[it went back]"))
        said = await inbox.hear(TurnEnd(run=1, turn=2, stop="error"))
        assert said[0] == RunEnd(run=1, reason="error")
    asyncio.run(go())


def test_inbox_abort(tmp_path):
    async def go():
        inbox = Alone(Inbox(Session(tmp_path / "s")))
        await inbox.hear(Send(content="go"))
        await inbox.hear(calls("a"), TurnEnd(run=1, turn=1, stop="tool_use"))
        assert await inbox.hear(Abort()) == [Cancel(call="a")]
        said = await inbox.hear(result("a", "[killed]\n"))
        assert types(said) == ["message", "run_end", "settled"], "the killed call is answered; no continue"
        assert said[1] == RunEnd(run=1, reason="aborted")
    asyncio.run(go())


def test_inbox_abort_while_talking(tmp_path):
    async def go():
        inbox = Alone(Inbox(Session(tmp_path / "s")))
        await inbox.hear(Send(content="go"))
        await inbox.hear(Send(content="later"))
        assert await inbox.hear(Abort()) == [Returned(content=[Text(text="later")]), Preempt()]
        # the provider finished before it was stopped: its calls are cancelled as they come
        assert await inbox.hear(calls("x")) == [Cancel(call="x")]
        said = await inbox.hear(TurnEnd(run=1, turn=1, stop="tool_use"), result("x", "[killed]\n"))
        assert types(said) == ["message", "run_end", "settled"]
    asyncio.run(go())


def test_inbox_keeps_ids(tmp_path):
    """Ids come from a model: as data, they are kept as they are."""
    evil = ["$(touch pwned1)", "../x", "`touch pwned2`"]

    async def go():
        inbox = Alone(Inbox(Session(tmp_path / "s")))
        await inbox.hear(Send(content="go"))
        said = await inbox.hear(calls(*evil), TurnEnd(run=1, turn=1, stop="tool_use"), *map(result, evil))
        assert [r.tool_use_id for r in said[0].message.content] == evil
    asyncio.run(go())


def test_tools_ids(tmp_path):
    """Ids as file names are made safe; a cancel or block for a call no one
    asked for is nothing."""
    evil1, up, evil2, evil3 = "$(touch pwned1)", "../x", "`touch pwned2`", "$(touch pwned3)"
    session = Session(tmp_path / "s")
    log = io.StringIO()

    async def script():
        yield Message(source="assistant", run=1, message=assistant(
            ToolUse(id=evil1, name="shell", input={"command": "echo one"}),
            ToolUse(id=up, name="shell", input={"command": "echo two"}),
            ToolUse(id=evil2, name="shell", input={"command": "sleep 39"})))
        await asyncio.sleep(0.5)
        yield Cancel(call=evil2)
        yield Cancel(call=evil3)
        yield Block(call=evil3, block=ToolResult(tool_use_id=evil3, content=[]))
        while log.getvalue().count('"type":"block"') < 4:
            await asyncio.sleep(0.05)
        yield Exit()

    t0 = time.monotonic()
    asyncio.run(Kernel(log).run([lambda bus: tools(bus, session)], script()))
    assert time.monotonic() - t0 < 5
    blocks = {e.call: e.block.status for e in map(Event.parse, log.getvalue().splitlines()) if isinstance(e, Block)}
    assert blocks == {evil1: "exit 0", up: "exit 0", evil2: "killed", evil3: None}
    assert (session.dir / "calls/___x.out").exists() and not (session.dir / "x.out").exists()
    assert not list(Path(tmp_path).rglob("pwned*")) and not list(Path.cwd().rglob("pwned*"))


def test_answered():
    use = assistant(Text(text="ok"), ToolUse(id="t1", name="shell", input={}), ToolUse(id="t2", name="shell"))
    half = user(ToolResult(tool_use_id="t2", content=[Text(text="[exit 0]\n")]), Text(text="next"))
    fixed = answered([user(Text(text="hi")), use, half, use])
    assert [m.role for m in fixed] == ["user", "assistant", "user", "assistant", "user"]
    assert [b.tool_use_id for b in fixed[2].content[:2]] == ["t1", "t2"]
    assert fixed[2].content[0].text == INTERRUPTED and fixed[2].content[2] == Text(text="next")
    assert [b.text for b in fixed[4].content] == [INTERRUPTED, INTERRUPTED]
