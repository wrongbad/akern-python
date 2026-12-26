"""The inbox: the sequencer. It decides when things go into the conversation,
and when the model talks.

It holds what waits to go in (what was sent, and jobs' late results) and the
turn's tool results; whenever the model is not talking, all that is due goes in
as one user message. Every call is answered in that message: one still running,
by a note that it is now a job. A message waits for the turn's calls, but not
for long: it asks the tools to hurry, and the slow ones go on as jobs.

It alone decides what an abort stops (preempt, cancel), so the other actors
hear those decisions in order, after the events they concern.

Its life is written as it goes, top to bottom: settled, then at work, a run at
a time, each run a turn at a time. Where it is in that code is its state.
(`async for e in X: yield e` is `yield from X`, for async generators: while it
waits, it still hears everything, and says what each event calls for.)
"""

from collections.abc import AsyncIterator, Callable

from .events import (
    Abort, Block, Cancel, ChatMessage, ContentBlock, Continue, Eof, Error, Event, Exit, Hurry,
    Job, Message, Preempt, Queued, Returned, RunEnd, RunStart, Send, Settled, Text, ToolResult,
    TurnEnd,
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
        self.news: list[Text] = []  # jobs' late results, waiting to go in
        self.calls: dict[str, ToolResult | None] = {}  # the turn's calls, in order: answered, or not yet
        self.jobs: set[str] = set()  # calls answered by a note, still running
        self.talking = False  # between continue and turn_end
        self.aborted = False
        self.stop = ""  # how the last turn ended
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
        reason = "aborted" if self.aborted else "error" if self.stop == "error" else "done"
        yield RunEnd(run=self.runs, reason=reason)

    async def turn(self) -> AsyncIterator[Event]:
        """The model talks; then each call it asked for is answered, or goes on
        as a job. A message waiting for them asks them, once, to hurry."""
        self.talking = True
        async for e in self.until(lambda: not self.talking): yield e
        hurried = False
        while self.pending:
            if self.due and not self.aborted and not hurried:
                hurried = True
                yield Hurry()
            async for e in self.hear(): yield e

    def delivery(self) -> Message | None:
        """What is due, as one user message: an answer for each of the turn's
        calls first, in call order; then, unless the run is aborted, what waits."""
        results: list[ContentBlock] = list(self.calls.values())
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
            case TurnEnd(stop=stop):
                self.talking, self.stop = False, stop
            case Job(call=id) if id in self.pending:
                self.calls[id] = self.job_note(id)
                self.jobs.add(id)
            case Block(call=id, block=result) if id in self.pending:
                self.calls[id] = result
            case Block(call=id, block=result) if id in self.jobs:
                # its call was answered: its result is news, and wakes the model
                self.jobs.remove(id)
                self.news.append(Text(text=f"[the job {id} has ended] {result.text}"))
            case Eof():
                self.eof = True

    def job_note(self, id: str) -> ToolResult:
        text = (f"[a job now: its result comes later, in a message of its own. "
                f"Its output: {self.session.output(id)}]")
        return ToolResult(tool_use_id=id, content=[Text(text=text)])
