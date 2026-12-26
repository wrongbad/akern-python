"""The inbox: the sequencer. It decides when things go into the conversation,
and when the model talks.

It holds what waits to go in (what was sent, and jobs' late results) and the
turn's tool results; whenever the model is not talking, all that is due goes in
as one user message. Every call is answered in that message: one still running,
by a note that it is now a job. A message never waits for a call: the calls
still running go on as jobs.

It alone decides what an abort stops (preempt, cancel), so the other actors
hear those decisions in order, after the events they concern.

Its life is written as it goes, top to bottom: settled, then at work, a run at
a time, each run a turn at a time. Where it is in that code is its state.
(`async for e in X: yield e` is `yield from X`, for async generators: while it
waits, it still hears everything, and says what each event calls for.)
"""

from collections.abc import AsyncIterator, Callable

from .events import (
    Abort, Block, Cancel, ChatMessage, ContentBlock, Continue, Eof, Error, Event, Exit, Job,
    Message, Preempt, Queued, Returned, Reverted, RunEnd, RunStart, Send, Settled, Text, ToolResult,
    ToolStart, TurnEnd,
)
from .kernel import Bus
from .session import Session


class Closed(Exception):
    """The bus has ended: someone said exit."""


class Inbox:
    def __init__(self, session: Session):
        self.session = session
        self.runs = sum(isinstance(e, RunStart) for e in session.history)
        self.sent: list[ContentBlock] = []  # what was sent, waiting to go in
        self.news: list[ContentBlock] = []  # jobs' late results, and other news, waiting to go in
        self.calls: dict[str, ToolResult | None] = {}  # the turn's calls, in order: answered, or not yet
        self.pids: dict[str, int] = {}  # the process group of each call that was started
        self.jobs: set[str] = set()  # calls answered by a note, still running
        self.talking = False  # between continue and turn_end
        self.aborted = False
        self.failed = False  # the last run ended in an error
        self.stop = ""  # how the last turn ended
        self.used = 0  # the context's tokens, as of then
        self.eof = False

    @property
    def due(self) -> bool:
        return bool(self.sent or self.news)

    @property
    def pending(self) -> list[str]:
        return [id for id, answer in self.calls.items() if answer is None]

    async def __call__(self, bus: Bus) -> AsyncIterator[Event]:
        self.events = aiter(bus)
        try:
            while True:
                # Settled: wait for something to deliver, or the end.
                async for e in self.until(lambda: self.due or self.eof): yield e
                if not self.due:
                    yield Exit()
                    return
                # At work: a run for what is due, and for what jobs bring back.
                while self.due or self.jobs:
                    async for e in self.until(lambda: self.due or not self.jobs): yield e
                    if self.due:
                        async for e in self.run(): yield e
                yield Settled()
        except Closed:
            return

    async def run(self) -> AsyncIterator[Event]:
        """What is due goes in, the model answers, its calls are answered; again,
        until nothing more is due."""
        self.runs += 1
        self.aborted = False
        yield RunStart(run=self.runs)
        while message := self.delivery():
            yield message
            if self.aborted:
                break
            yield Continue()
            async for e in self.turn(): yield e
        self.failed = self.stop == "error" and not self.aborted
        yield RunEnd(run=self.runs, reason="aborted" if self.aborted else "error" if self.failed else "done")

    async def turn(self) -> AsyncIterator[Event]:
        """The model talks; then each call it asked for is answered, or goes on
        as a job, at the latest when there is something to tell the model."""
        self.talking = True
        async for e in self.until(lambda: not self.talking): yield e
        while self.pending:
            if self.due and not self.aborted and all(id in self.pids for id in self.pending):
                for id in self.pending:
                    self.to_job(id)
                    yield Job(call=id)
                return
            async for e in self.hear(): yield e

    def delivery(self) -> Message | None:
        """What is due, as one user message: an answer for each of the turn's
        calls first, in call order, and how full the context is; then, unless the
        run is aborted, what waits."""
        results: list[ContentBlock] = list(self.calls.values())
        if results and self.used:
            meter = Text(text=f"[context: {self.used} tokens]")
            results[-1] = results[-1].model_copy(update={"content": [*results[-1].content, meter]})
        waiting: list[ContentBlock] = []
        if not self.aborted:
            waiting, self.sent, self.news = self.sent + self.news, [], []
        self.calls = {}
        source = "+".join(name for name, part in [("results", results), ("inbox", waiting)] if part)
        if not source:
            return None
        return Message(source=source, run=self.runs, message=ChatMessage(role="user", content=results + waiting))

    async def until(self, done: Callable[[], bool]) -> AsyncIterator[Event]:
        while not done():
            async for e in self.hear(): yield e

    async def hear(self) -> AsyncIterator[Event]:
        """Hears the next event, and says what it calls for."""
        match await anext(self.events, None):
            case None:
                raise Closed
            case Send() as send:
                if not (blocks := send.blocks()):
                    yield Error(where="send", message="nothing to send")
                    return
                self.sent += blocks
                yield Queued(when=send.when, n=len(self.sent))
                if send.when == "now" and self.talking:
                    yield Preempt()
            case Abort(jobs=jobs):
                if self.sent:
                    yield Returned(content=self.sent)
                    self.sent = []
                for id in self.pending:
                    yield Cancel(call=id)
                if jobs:  # their results are not news
                    for id in self.jobs:
                        yield Cancel(call=id)
                    self.jobs.clear()
                if self.talking:
                    yield Preempt()
                self.aborted = True  # an abort outside a run has nothing to end: run() starts afresh
            case Message(source="assistant", message=message):
                for use in message.tool_uses:
                    self.calls[use.id] = None
                    if self.aborted:  # asked for before the provider was stopped
                        yield Cancel(call=use.id)
            case TurnEnd(stop=stop, usage=usage):
                self.talking, self.stop = False, stop
                self.used = usage.total if usage else self.used
            case Reverted(message=message):
                self.news.append(Text(text=f"[{message}]"))
            case ToolStart(call=id, pid=int(pid)):
                self.pids[id] = pid
            case Job(call=id) if id in self.pending:
                self.to_job(id)
            case Block(call=id, block=result) if id in self.pending:
                self.calls[id] = result
            case Block(call=id, block=result) if id in self.jobs:
                # its call was answered: its result is news, and wakes the model
                self.jobs.remove(id)
                self.news += [Text(text=f"[the job {id} has ended] {result.text}"), *result.images]
            case Eof():
                self.eof = True

    def to_job(self, id: str) -> None:
        """Answers a call that still runs, with a note: it goes on as a job."""
        text = (f"[a job now: its result comes later, in a message of its own. "
                f"Its output: {self.session.output(id)}. "
                f"Its process group is {self.pids[id]}; to stop it: kill -- -{self.pids[id]}]")
        self.calls[id] = ToolResult(tool_use_id=id, content=[Text(text=text)])
        self.jobs.add(id)
