# akern

A small Python agent that keeps listening. Type while it works. Slow commands
continue in the background, and their results wake the agent when they arrive.

**akern runs shell commands without asking for approval.** It reads `AGENTS.md`
or `CLAUDE.md` from the repository root down to your working directory.

## Get started

Install with [uv](https://docs.astral.sh/uv/) and choose a model your account supports.

```bash
git clone https://github.com/wrongbad/akern-python
uv tool install -e ./akern-python
akern-proxy login chatgpt
export AKERN_MODEL=chatgpt/gpt-5.5
akern
```

Run `akern SESSION` to name a session or resume it. Ctrl-D lets the agent
finish. Ctrl-C stops it immediately.

To use LiteLLM or another Responses API directly, skip proxy login and run
`AKERN_BASE_URL=http://localhost:4000/v1 AKERN_MODEL=my-model akern`. Set `AKERN_API_KEY` if needed.

## Choose a frontend

Use `akern` for scripts and subagents. One nonempty input line sends one prompt.
Assistant text goes to stdout. The session path, tool starts, retries and errors
go to stderr. For compatibility, lines beginning with a JSON object of type
`send`, `abort` or `exit` are commands. Use the structured mode to send arbitrary
multiline text as a single prompt.

    echo "Review the diff" | akern review
    printf '%s\n' '{"type":"send","id":"a","content":"Review the diff"}' | akern --json review

For interactive editing, install the optional frontend from this checkout.

    uv tool install --force -e '.[tui]'
    akern-tui review

The editor and transcript have separate buffers. Enter sends, Alt+Enter inserts
a newline, and Up/Down navigate lines and history. Page Up/Down scroll the
transcript. Ctrl+C clears a draft, aborts foreground work, or quits when idle.
Ctrl+D on an empty draft waits for completion. Ctrl+Q exits immediately.
The visible transcript keeps the last 200,000 characters of this run.
Earlier prompts are available through history. The full log remains on disk.

For an ACP v1 or v2 preview client, set the stdio agent command to `akern-acp`.
It uses the same environment and executes commands in the requested working
directory **without asking for approval**. Only connect a trusted client.
Read the [event and ACP interface](FRONTENDS.md) for details.

## Switch models in Bash

Run `akern-proxy status` to see your connections. `chatgpt/` uses your
subscription and `openai/` uses a paid API key. See the [proxy guide](akern_proxy/README.md)
for other providers and credential storage.

Put your default and shortcuts in `~/.bashrc`, using models you've configured.

```bash
export AKERN_MODEL=claude/opus
alias akern-deepseek='AKERN_MODEL=openrouter/deepseek/deepseek-chat akern'
alias akern-astra='AKERN_MODEL=chatgpt/gpt-6.3-astra akern'
```

`akern-deepseek SESSION` switches models for that run and its subagents.
In scripts and agent instructions, set the model directly.

```bash
echo "Review the diff" | AKERN_MODEL=claude/haiku akern
```

Set `AKERN_EFFORT` for reasoning effort and `AKERN_SHELL` to change the shell from Bash.

## Under the hood

Start with `run()` in [agent.py](akern/agent.py). The [event interface](akern/interface.py),
[system prompt](akern/prompt.py), and [Responses client](akern/responses.py) are
separate. To add a tool, put a command on your PATH and describe it in `AGENTS.md`.

`SESSION` logs every event. You and the agent can edit `SESSION.d/context.jsonl`
between turns to shorten the conversation. Full command output stays in
`SESSION.d/calls/ID.out`.

[How the agent works](akern/README.md) · [Bash version](https://github.com/wrongbad/akern-bash)
