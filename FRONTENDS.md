# Frontend interface

All four commands run the same Python agent in process. No frontend spawns
another akern process. A session has one writer at a time.

    from akern.interface import Agent

    async def example(path):
        agent = Agent(path)
        agent.submit({"type": "send", "content": "Review the diff"})
        agent.submit({"type": "eof"})
        return await agent.serve(print)

Call `serve(emit)` once. The callback receives dictionaries in order and should
return promptly. Use `submit` on the same asyncio loop to send more commands
during execution. `history()` yields public events from the existing session
before starting. `Agent(path, cwd=directory)` binds instructions and shell
execution to that directory without changing the Python process directory.

## Native JSONL v1

`akern --json [SESSION]` puts one UTF-8 JSON object on each line of stdin
and stdout. Output is flushed after each event. Malformed commands emit
an error and set a nonzero exit status. Empty lines are ignored.

```jsonl
{"type":"send","id":"m1","content":"Try the tests"}
{"type":"send","id":"m2","content":"Check the logs too","when":"now"}
{"type":"abort","jobs":false}
{"type":"eof"}
```

The caller can supply a nonempty string ID or accept a generated one. Use a
fresh ID for each send. Content can be text or a nonempty list of supported
text and image blocks. The send echo indicates receipt. An `accepted` event
with the same ID means insertion into conversation context. An abort can
instead produce `rejected` for held input. Normal sends wait for the next
step. Setting `when` to `now` interrupts current model generation.
Abort keeps background jobs unless `jobs` is true. EOF drains outstanding
work. The `exit` command terminates immediately.

| Event | Useful fields |
|---|---|
| hello | version, session, model |
| send, accepted, rejected | id for submitted prompts, content on send, reason on rejection |
| run_start, run_end | reason on end (done, aborted, error) |
| turn_start, turn_end | turn on start, stop and usage on end |
| thinking, text_delta | optional provider summary on thinking, text on delta |
| tool_start, job, block | call, input, pid when available, block and output path on completion |
| retry, error | message |
| exit | end of session process |

A run can end while jobs continue. A job's eventual block may trigger a new
run without a human prompt. Session logs also contain internal records such as
system prompts and context messages. Those records are outside the public
event interface. Public events can still contain sensitive tool output.

## Agent Client Protocol

`akern-acp` uses newline-delimited JSON-RPC on stdio. The client selects the version at initialization. With the
[ACP v2 preview](https://agentclientprotocol.com/protocol/v2/overview), it supports initialize, session/new, session/list, session/resume,
session/prompt, session/cancel, session/update, session/close, session/set_config_option and tool_call/cancel.
It accepts text and resource links (rendered as text without fetching).
ACP v1 clients such as Zed can send protocolVersion 1 with optional clientInfo.
They receive the final stopReason when foreground work finishes. Use session/load
for history on v1. On v2, send protocolVersion 2 and info. Prompt insertion
is acknowledged immediately and state updates report completion separately.
The server never downgrades a v2 request to v1. To check the negotiated version
in Zed, open `dev: open acp logs` and look for the initialize exchange.

No MCP, authentication UI, or permission dialogs are provided.
Sign in to a provider before starting, or before sending the message again.

session/new, session/load and session/resume return a `model` select option with the available
models. Change it with session/set_config_option at any time; the next model request uses it.
The list is looked up at each of these, and a slow one arrives in a config_option_update.
Each session keeps its pick, which also becomes the default of new sessions.

Each ACP session has its own directory under
`$XDG_STATE_HOME/akern/acp` (default `~/.local/state/akern/acp`).
Use an absolute cwd and resume from the same directory. Omit replayFrom
to reconnect without history. Set it to `{"type":"start"}` to replay the
retained transcript before the response. An idempotencyKey reuses an inserted
message ID within the session. Foreground cancellation preserves background
work. On v2, tool_call/cancel kills one running command and the turn goes on
without it. Closing releases the whole session, including running commands.
A session closed before its first prompt is discarded. Resuming a session that is still open
reports its running commands and current state again, without restarting anything.

## Local checks

    uv run python -m unittest discover -s frontend_tests -v

These tests use a simulated model, real agent scheduling and a local shell.
No API credentials are needed.
