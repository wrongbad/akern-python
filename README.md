# akern, in Python

A port of [akern-bash](https://github.com/wrongbad/akern-bash)'s akern: an agent built as a concurrent
actor bus. Read that README for the story of why; this one says how the
same design reads in Python.

## Install

With [uv](https://docs.astral.sh/uv/):

```bash
uv tool install git+https://github.com/wrongbad/akern-python
```

Or, to work on it, from a clone, where your edits take effect at once:

```bash
git clone https://github.com/wrongbad/akern-python
uv tool install -e ./akern-python
```

Either way, `akern` is then on your PATH (if your shell does not find it, run
`uv tool update-shell` once and open a new one):

```bash
akern [SESSION]          # AKERN_PROVIDER=echo: no key needed
```

Everything that happens is an event. Every actor hears every event, in one
order, and says its own, which go to the back of the bus and come round to
everyone. No part of the program runs the conversation, so you can talk to it
while it works, commands go on as jobs, and subagents are just commands.

## The shape

An **actor** is an async generator over the bus. It hears events and yields
what it has to say:

```python
async def tools(bus: Bus, session: Session) -> AsyncIterator[Event]:
    async for event in bus:
        match event:
            case Message(source="assistant", message=message):
                for use in message.tool_uses:
                    yield ToolStart(call=use.id, name=use.name, input=use.input)
                    ...
            case Cancel(call=id) if id in running:
                running[id].kill()
```

An actor never does slow work. Anything that takes time is a **worker**: an
async iterator of its own, which the kernel drains onto the bus as it yields.
A provider's turn is one, a tool call is one, a timer is one:

```python
async def job_after(self, seconds: float) -> AsyncIterator[Event]:
    await asyncio.sleep(seconds)
    if self.status is None and not self.job:
        self.job = True
        yield Job(call=self.use.id)
```

**Events** are pydantic models ([`events.py`](akern/events.py)), so they
read and write their own JSON, and `match` routes them by type and by field.
An event of a type no one knows is still read, kept, and passed on.

The **kernel** ([`kernel.py`](akern/kernel.py), about 50 lines of code)
gives each actor its own unbounded queue. `say` writes the event to the
session file and puts it in every queue, so everyone hears the same order,
and whoever speaks never waits for whoever listens.

```python
kernel = Kernel(log)
await kernel.run([Inbox(session), model, tools, show], head=typed(session))
```

| Actor | Its job |
|---|---|
| [`input`](akern/input.py) | the head: what is typed becomes `send`, a `{` line is a command, then `eof` |
| [`inbox`](akern/inbox.py) | **when**: what is due goes in as one user message; runs, hurry, preempt, abort |
| [`model`](akern/model.py) | **talking**: on `continue`, a provider's turn, in a worker it can stop |
| [`tools`](akern/tools.py) | **doing**: each `tool_use` runs in a worker, and ends in a `block` |
| [`show`](akern/show.py) | the events as a person reads them |

## What falls out

**State as position.** The bash inbox keeps flags (`open`, `busy`, `settled`,
`hurried`) and decides what to do after every event. Here the inbox's life is
written top to bottom, and where it is in that code is its state:

```python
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
```

`async for e in X: yield e` is `yield from X` for async generators. A run is
a loop of turns, a turn is "wait until the model stops talking, then until its
calls are answered", and `hurried` is a local. What is left is data (what was
sent, the turn's calls, the jobs) and one flag the other events need
(`talking`).

**Stopping is cancelling.** Preempt cancels the turn's task. The relay that
drains the provider catches the cancellation and ends the turn `aborted`, with
the text it streamed so far. A provider is just an async generator of events
and a final `Result`; it knows nothing of being stopped
(see [`providers/echo.py`](akern/providers/echo.py)).

**A process group per call.** Each call runs with `process_group=0`, so killing
it is one `killpg`: everything it started goes, even what its parent left
behind. No walking the process tree.

**Signals are events.** Ctrl-C, SIGTERM and SIGHUP say `exit`, and the kernel
shuts down the way it always does: the tools kill their calls, the model stops
its turn. A second Ctrl-C ends it at once. Run it again on the same session,
and every call that never answered is answered `[interrupted]`.

**No locks, no fds.** One event loop on one thread: `say` is atomic, so the
bash version's fd 3, its one-byte-pipe mutex, and its bus file all go.

## Running

```bash
export OPENAI_API_KEY=sk-... AKERN_MODEL=gpt-5    # or AKERN_PROVIDER=echo
akern [session]
```

Type, and it answers; type again while it works, and it reads you at its next
step. `{"type":"send","content":"stop","when":"now"}` interrupts the model;
`{"type":"abort"}` ends the run (`"jobs":true` kills jobs too). Ctrl-D ends
once it is done. The session file is every event, one per line; the bash
version's [events.md](https://github.com/wrongbad/akern-bash/blob/main/docs/events.md) lists them.

| Variable | |
|---|---|
| `AKERN_PROVIDER` | `openai` (default): any Chat Completions server, by `OPENAI_BASE_URL`; `echo`: echoes you, and runs shell commands for lines starting with `!` |
| `AKERN_MODEL` | the model; else `OPENAI_MODEL` |

## Tests

From a clone:

```bash
uv run pytest
```

About 20 seconds, in parallel, with no key and no network: the whole kernel
as a person runs it, signals and all ([`test_kernel.py`](tests/test_kernel.py));
actors alone, handed events one at a time with no kernel
([`test_actors.py`](tests/test_actors.py)); and the OpenAI provider against a
mock server ([`test_openai.py`](tests/test_openai.py)).
