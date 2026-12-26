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
                    yield ToolStart(call=use.id, name=use.name, input=use.input, pid=call.pid)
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
| [`inbox`](akern/inbox.py) | **when**: what is due goes in as one user message; runs, preempt, abort |
| [`model`](akern/model.py) | **talking**: on `continue`, a provider's turn on [the context](akern/context.py), in a worker it can stop |
| [`tools`](akern/tools.py) | **doing**: each `tool_use` runs in a worker, and ends in a `block` |
| [`show`](akern/show.py) | the events as a person reads them |

## What falls out

**State as position.** The bash inbox keeps flags (`open`, `busy`, `settled`)
and decides what to do after every event. Here the inbox's life is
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
calls are answered". What is left is data (what was
sent, the turn's calls, the jobs) and one flag the other events need
(`talking`).

**A message never waits.** What you type while calls run goes in at once: the
calls still running go on as jobs, and their results come later. You speak up
because something is going the wrong way, and waiting only lets it go further.

**Stopping is cancelling.** Preempt cancels the turn's task. The relay that
drains the provider catches the cancellation and ends the turn `aborted`, with
the text it streamed so far. A provider is just an async generator of events
and a final `Result`; it knows nothing of being stopped
(see [`providers/echo.py`](akern/providers/echo.py)).

**A process group per call.** Each call runs with `process_group=0`, so killing
it is one `killpg`: everything it started goes, even what its parent left
behind. No walking the process tree. The model is told the group of a call that
goes on as a job, and stops it itself: `kill -- -PID`.

**Signals are events.** Ctrl-C, SIGTERM and SIGHUP say `exit`, and the kernel
shuts down the way it always does: the tools kill their calls, the model stops
its turn. A second Ctrl-C ends it at once. Run it again on the same session,
and every call that never answered is answered `[interrupted]`.

**No locks, no fds.** One event loop on one thread: `say` is atomic, so the
bash version's fd 3, its one-byte-pipe mutex, and its bus file all go.

## The model's own context

After [Freehand](https://arxiv.org/abs/2612.02442): give the model a shell, its
own memory and a meter, and let it decide the rest. There is one tool, and the
[prompt](akern/prompt.py) says how things work here, not how to work.

- **Memory.** What the model is sent is a file, `SESSION.d/context.jsonl`, one
  message per line. It has a shell, so it can edit it: drop a long log, sum up
  what is finished. The next turn sends the file as it is. No compaction
  happens on its behalf, and the session file still has every message.
- **Eyes.** `cat shot.png` shows it the image: PNG, JPEG, GIF or WebP
  ([`output.py`](akern/output.py)). It is in the context like any result, to
  prune once seen. (You can send one too: a `send` whose `content` has an
  `image` block.) Other output that is not text is only named, not shown.
  Nothing is cut to a size chosen here: "a way back", below, is for what is too
  much.
- **A meter.** Each turn's results end with `[context: 48213 tokens]`, if the
  provider says.
- **A way back.** A provider may reject what it is sent: a bad edit, or more
  than fits. Then the context goes back to the last that was accepted, plus what
  came since, with its long texts cut and images left out, and the model hears why.
  Nothing you typed is dropped, only cut if it is long; what was rejected is kept in
  `context.jsonl.rejected`. If that is rejected too, the run ends in an error.
  Other failures (no network, a bad key) leave the context alone.

What is new is added to the file as each turn starts, so every message is sent
at least once. But an edit slow enough to run on as a job writes over what was
added meanwhile; the prompt says so.

You can edit the file too. Delete it, between runs, and it is made again from
the session.

## Running

```bash
export OPENAI_API_KEY=sk-... AKERN_MODEL=gpt-5    # or AKERN_PROVIDER=echo
akern [session]
```

Or with Claude, through Claude Code, on its subscription; or by the API:

```bash
AKERN_PROVIDER=claude akern
```

```bash
ant auth login   # or set ANTHROPIC_API_KEY, ant CLI: https://platform.claude.com/docs/en/cli-sdks-libraries/cli/quickstart
AKERN_PROVIDER=anthropic akern
```

Type, and it answers; type again while it works, and it reads you at its next
step. `{"type":"send","content":"stop","when":"now"}` interrupts the model;
`{"type":"abort"}` ends the run (`"jobs":true` kills jobs too). Ctrl-D ends
once it is done; it exits 1 if its last run ended in an error. The session file is every event, one per line; the bash
version's [events.md](https://github.com/wrongbad/akern-bash/blob/main/docs/events.md) lists them.

| Variable | |
|---|---|
| `AKERN_PROVIDER` | [`openai`](akern/providers/openai.py) (default): any Chat Completions server, by `OPENAI_BASE_URL`; [`anthropic`](akern/providers/anthropic.py): Anthropic's API; [`claude`](akern/providers/claude.py): the `claude` CLI on your PATH; [`echo`](akern/providers/echo.py): echoes you, and runs shell commands for lines starting with `!` |
| `AKERN_MODEL` | the model; else, for `openai`, `OPENAI_MODEL`; for `anthropic`, `ANTHROPIC_MODEL` or `claude-opus-5-6`; for `claude`, what it picks |
| `AKERN_EFFORT` | how hard it thinks, such as `low`, `medium` or `high`; else the provider's default |
| `AKERN_SHELL` | what runs its commands, with `-c`: `bash`, if unset. The model is told which |

To change one, quit, and run it again on the same session.

A server that is busy, or cannot be reached, is asked again, up to 5 times over
15 seconds, if it had said nothing yet.

`anthropic` lets the API answer with another model when the one asked for
declines (`fallbacks`). Since the model may edit its context, thinking from
before an edit no longer holds; it is dropped, and the rest goes on.

## Tests

From a clone:

```bash
git submodule update --init
uv run pytest
```

About 20 seconds, in parallel, with no key and no network. They are
[akern-tests](https://github.com/wrongbad/akern-tests), the same for every akern:
strictly from outside, with a model they play themselves.
