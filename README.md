# akern

A small agent that keeps listening: talk to it while it works, and slow commands
go on as jobs. This one is in Python; [akern-bash](https://github.com/wrongbad/akern-bash) is the same
agent in bash, and explains the design step by step.

## Set up

With [uv](https://docs.astral.sh/uv/):

```bash
git clone https://github.com/wrongbad/akern-python
uv tool install -e ./akern-python    # puts akern on your PATH; your edits take effect at once
akern                                # or akern SESSION, to name one, or go on with it
```

Type at any time. Ctrl-D ends it once it is done, Ctrl-C at once.

## Configure

Environment variables are all there is. To change one, quit, and run akern again on the same session.

```bash
# any Chat Completions server (OpenAI's, if OPENAI_BASE_URL is unset)
export OPENAI_BASE_URL=https://openrouter.ai/api/v1 OPENAI_API_KEY=sk-or-...
export AKERN_MODEL=deepseek/deepseek-v4.1-flash-1214

# or Claude Code, on its subscription
export AKERN_PROVIDER=claude AKERN_MODEL=opus

# or Anthropic's API
ant auth login   # or set ANTHROPIC_API_KEY, ant CLI: https://platform.claude.com/docs/en/cli-sdks-libraries/cli/quickstart
export AKERN_PROVIDER=anthropic      # claude-opus-5-6, unless AKERN_MODEL is set

export AKERN_EFFORT=high             # how hard it thinks; the provider's default, if unset
export AKERN_SHELL=zsh               # what runs its commands; bash, if unset
```

It reads `AGENTS.md`, or `CLAUDE.md`, from the repository's root down to where you are.
It asks no one before it runs a command.

## Hack

It is small, and meant to be edited: [`agent.py`](akern/agent.py) is the agent,
[`__main__.py`](akern/__main__.py) the keyboard and the screen, and [`prompt.py`](akern/prompt.py) all that the model is told. For a new tool, put a command on your PATH, and name it in `AGENTS.md`.

A **provider** is a file in [`akern/providers`](akern/providers) with one function, `stream`; whatever
else that takes stays inside it, as in [`claude.py`](akern/providers/claude.py). This one,
`mix.py`, has Claude answer you, and a cheaper model do the legwork (`AKERN_PROVIDER=mix`, with
`OPENAI_MODEL` set and `AKERN_MODEL` not):

```python
from . import anthropic, openai


async def stream(request):
    you_spoke = request["messages"][-1]["content"][0]["type"] == "text"  # not a command's result
    async for event in (anthropic if you_spoke else openai).stream(request):
        yield event
```

Everything that happens is an event, a dict: see them in any session file. An **actor** is a function
that hears them all, and can say its own. This one stops a run at 50 turns, once it is in `serve()`, in
[`__main__.py`](akern/__main__.py), and named in its `bus.run(Screen().show, agent.hear)`:

```python
async def limit(event):
    if event["type"] == "turn_start" and event["turn"] == 50:
        bus.say("abort")
```

Its **context** is a file, `SESSION.d/context.jsonl`, one message per line, sent as it is each turn.
You can edit it, and so can akern itself, to drop or shorten what is done with; quickly, as what is new
is added when the next turn starts. If its next turn fails, whatever the reason, the context goes back
to before it, once, and akern is told why. What each command printed stays in `SESSION.d/calls/ID.out`.

A **subagent** is a command like any other: `echo "a task" | akern`.

A **script** can type events too, and read them back from the session file:

```bash
echo '{"type":"send","content":"stop, wrong file","when":"now"}'     # typed in: interrupts the model
jq -c 'select(.type == "tool_start") | .input.command' SESSION       # every command it ran
```

Then see what broke, with no key and no network:

```bash
git submodule update --init
AKERN=.venv/bin/akern uv run pytest     # the akern to test
uv run ruff format                      # tidy up
```
