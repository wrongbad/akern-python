"""The kernel: one stream of events, which every actor hears in the same order.

An actor is an async generator over the bus. It hears every event, in the order
they were said, and yields the events it has to say, which join the back of the
bus and come round to everyone, itself included. No actor calls another; they
agree only on events (events.py).

An actor never does slow work: one that stops listening falls behind. Anything
that takes time goes in a *worker*, an async iterator of its own that the
kernel drains onto the bus as it yields: a provider's turn, a tool call, a timer.

    kernel = Kernel(log)
    await kernel.run([inbox, model, tools, show], head=typed())
"""

import asyncio
from collections.abc import AsyncIterator, Awaitable, Callable
from typing import TextIO

from .events import Error, Event, Exit

type Worker = AsyncIterator[Event]
type Actor = Callable[[Bus], Worker | Awaitable[None]]  # one that says nothing only listens


class Bus:
    """The bus, as one actor hears it: every event said, in order, until exit."""

    def __init__(self, kernel: "Kernel"):
        self.kernel = kernel
        # No limit: whoever says an event never waits for whoever hears it.
        self.heard: asyncio.Queue[Event] = asyncio.Queue()

    async def __aiter__(self) -> AsyncIterator[Event]:
        while True:
            event = await self.heard.get()
            yield event
            if isinstance(event, Exit):
                return

    def spawn(self, worker: Worker) -> asyncio.Task:
        return self.kernel.spawn(worker)


class Kernel:
    def __init__(self, log: TextIO | None = None):
        self.log = log  # the session: every event, in the order said
        self.buses: list[Bus] = []
        self.workers: set[asyncio.Task] = set()
        self.closed = False

    def say(self, event: Event) -> None:
        """Puts an event on the bus: in the session, and in every actor's ear."""
        if self.closed:  # after exit, no one listens
            return
        if self.log:
            self.log.write(event.dump() + "\n")
            self.log.flush()
        for bus in self.buses:
            bus.heard.put_nowait(event)
        self.closed = isinstance(event, Exit)

    def spawn(self, worker: Worker) -> asyncio.Task:
        """Starts a worker, and says what it yields, as it comes. It starts at
        once, so a worker stopped right away still gets to say its last."""
        task = asyncio.create_task(self.drain(worker), eager_start=True)
        self.workers.add(task)
        task.add_done_callback(self.workers.discard)
        return task

    async def drain(self, events: Worker) -> None:
        try:
            async for event in events:
                self.say(event)
        except Exception as e:  # a worker's bug is an event, not a hang
            self.say(Error(where="worker", message=f"{type(e).__name__}: {e}"))

    async def run(self, actors: list[Actor], head: Worker) -> None:
        """Runs the actors, with head (what is typed) as the first worker, until
        exit has come round to every actor; then stops what is left."""
        self.buses = [Bus(self) for _ in actors]
        acting = [asyncio.create_task(self.act(actor, bus)) for actor, bus in zip(actors, self.buses)]
        self.spawn(head)
        await asyncio.gather(*acting)
        for worker in list(self.workers):
            worker.cancel()
        await asyncio.gather(*self.workers, return_exceptions=True)

    async def act(self, actor: Actor, bus: Bus) -> None:
        match actor(bus):
            case AsyncIterator() as said:
                async for event in said:
                    self.say(event)
            case listening:
                await listening
