# akern

A small Python agent that keeps listening. Type while it works. Slow commands
continue in the background, and their results wake the agent when they arrive.

**akern runs shell commands without asking for approval.** It reads `AGENTS.md`
or `CLAUDE.md` from the repository root down to your working directory.

## Get started

For guided setup, use [the interactive frontend](#choose-a-frontend). For the plain CLI, install with [uv](https://docs.astral.sh/uv/) and choose a model your account supports.

```bash
git clone https://github.com/wrongbad/akern-python
uv tool install -e ./akern-python
akern-proxy login chatgpt
export AKERN_MODEL='chatgpt/YOUR_MODEL_ID'
akern
```

Run `akern SESSION` to name a session or resume it. Ctrl-D lets the agent
finish. Ctrl-C stops it immediately.

To use LiteLLM or another Responses API directly, skip proxy login and run
`AKERN_BASE_URL=http://localhost:4000/v1 AKERN_MODEL=my-model akern`. Set `AKERN_API_KEY` if needed.

## Choose a frontend

Use `akern` for scripts and subagents. One nonempty input line sends one prompt.
Assistant text goes to stdout. The session path, model, tool starts, retries
and errors go to stderr. For compatibility, lines beginning with a JSON object of type
`send`, `abort` or `exit` are commands. Use the structured mode to send arbitrary
multiline text as a single prompt.

    echo "Review the diff" | akern review
    printf '%s\n' '{"type":"send","id":"a","content":"Review the diff"}' | akern --json review

For interactive editing, install the optional frontend from this checkout.

    uv tool install --force -e '.[tui]'
    akern-tui review

The interactive frontend uses normal terminal scrollback. On first use it
guides you through choosing a provider, signing in and choosing one of its
models. Use the arrows and Enter to pick, and type words to filter a long list.
The lists come from the providers, or from `/models` at AKERN_BASE_URL. If there
is no list, you can try again, choose another provider or type a model ID.

- Commands leave one compact line with exit status and output line count.
  Ctrl+O or `/details` opens recent activity. Select a heading with ↑↓,
  press Enter to expand or collapse, page through output with PgUp/PgDn,
  and press q to return to your draft. The viewer takes a snapshot when opened.
  It retains up to 100 recent entries within a roughly 12-million-character budget.
  The session keeps the original command files under `SESSION.d/calls/`.
  Thinking headings appear only for provider-supplied reasoning summaries.
- `/model` changes the model for the next turn. `/login` signs in again.
- `/help` shows shortcuts. Enter sends and Alt+Enter adds a newline to a draft.
- Ctrl+C clears the draft, aborts work or quits when idle. Ctrl+D on an empty
  draft finishes outstanding work. Ctrl+Q exits immediately.

The TUI remembers your selection under `~/.config/akern/` (or XDG_CONFIG_HOME),
separately for each remote endpoint. AKERN_MODEL takes priority at launch.
The plain CLI keeps using the environment. If authentication expires
or a model is rejected, choose a repair and retry without retyping the prompt.
Changing providers before retrying sends the existing context to the new provider.
With AKERN_BASE_URL set to an akern-proxy, such as in nuthouse, ChatGPT and Claude
sign-ins work the same way. You open a link in your browser, and the proxy keeps the login.

ChatGPT device login prints a clickable URL and opens the page on a local
graphical terminal. Use `akern-proxy login chatgpt --no-browser` or set
`AKERN_NO_BROWSER=1` to keep it manual. SSH and piped output skip auto-open.

For an ACP v1 or v2 preview client, set the stdio agent command to `akern-acp`.
The client's own model selector lists the models of every provider you are signed in to,
or `/models` at AKERN_BASE_URL. A new session starts with AKERN_MODEL if it is set, then
the last model picked there or in the TUI, then the first one listed.
It uses the same environment and executes commands in the requested working
directory **without asking for approval**. Only connect a trusted client.
Read the [event and ACP interface](FRONTENDS.md) for details.

## Build container images

    docker build -t akern:dev .
    docker build -t akern-proxy:dev --target proxy .

`akern:dev` holds akern and its own Python in `/opt/agent`, which also runs when copied
into another glibc image. `akern-proxy:dev` is the model proxy with the Claude CLI. Add
`--build-arg CLAUDE_VERSION=X` to choose its version.
[nuthouse](https://github.com/wrongbad/nuthouse) runs the two together, with no internet
access for akern.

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
