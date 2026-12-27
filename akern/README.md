# How akern works

Start with `run()` in [agent.py](agent.py). The keyboard, model, commands and
timers all write to one queue. The loop logs each event, yields it to the screen,
then decides whether to start another turn.

`Context.turn()` loads the edited conversation, asks [responses.respond()](responses.py)
for a reply, and saves a checkpoint before starting the commands together.
The context file holds one Responses item per line. New items are appended
when the next turn starts. If that turn fails, akern restores the last good
checkpoint once and tells the model why.

Each command owes the turn one answer, in request order. A deadline ends the
wait for one command. New input ends the wait for all running commands. A
background notice counts as an answer. The command continues as a job and
its output joins the next user message when it finishes.

## Script a session

A subagent is a command like any other. Pipe a task to `akern` and it prints
its session path first. Pipe more instructions to `akern SESSION` to continue.

You can also write JSON events to a running agent's stdin. The first example
interrupts the model. The second kills foreground and background process groups.

```jsonl
{"type":"send","content":"stop, wrong file","when":"now"}
{"type":"abort","jobs":true}
```

Read the event log to see every command that started.

```bash
jq -r 'select(.type == "tool_start") | .input.command' SESSION
```

## Test from the repository root

The tests use mock servers on localhost. No accounts are needed.

```bash
git submodule update --init
AKERN=.venv/bin/akern uv run pytest
uv run ruff format
```
