# akern-proxy

`akern` calls the proxy in process by default. Run `akern-proxy login` and follow
the prompts, or give it a connection name. Then set `AKERN_MODEL=connection/model`.
Everything after the first slash goes to that endpoint as the model name.

```bash
akern-proxy login chatgpt          # follow the device login prompt
AKERN_MODEL=chatgpt/gpt-5.5 akern  # choose a model your subscription supports

akern-proxy login openrouter       # enter the key at the hidden prompt
AKERN_MODEL=openrouter/openai/gpt-5.5 akern

akern-proxy login work             # choose a protocol, enter the URL and key
AKERN_MODEL=work/my-model akern
```

| Built-in connection | How it authenticates |
|---|---|
| `chatgpt` | ChatGPT device login with Codex access. No Codex installation needed |
| `openai` | OpenAI API key, billed through the Responses API |
| `openrouter` | OpenRouter key, via Chat Completions |
| `anthropic` | Anthropic API key, via Messages |
| `claude` | The installed Claude CLI's own login |

For a new name, choose `responses`, `chat`, `anthropic` or a separate `chatgpt`
account. Include the version in a Responses or Chat Completions base URL
(e.g. `http://localhost:8000/v1`). Leave the key blank for a local server with
no authentication. For Anthropic Messages use the base URL before `/v1/messages`.

`akern-proxy status` shows built-in and custom connections and checks Claude’s
CLI login. Saved credentials are listed without contacting the provider or
printing secrets. Use `akern-proxy status NAME` to check one connection. Repeat
`login NAME` to renew credentials. `logout NAME` removes the local entry.
To change a custom endpoint, log out and add it again. For `claude`, these
commands delegate to Claude Code and share its normal login, including logout.

The CLI stores API keys and rotating OAuth tokens **in plaintext** in
`~/.config/akern-proxy/config.toml` (or under `$XDG_CONFIG_HOME`), mode `0600`.
Keep it private. Commands running as you can read it. Updates are locked and
atomic. The proxy never falls back from a subscription to a paid key. It ignores
`OPENAI_API_KEY` and `OPENAI_BASE_URL`, so you can keep using them for other tools.
If you used the earlier `codex/` connection, run `akern-proxy login chatgpt`
once and switch to `chatgpt/`. The old CLI credentials are left alone.

## Use another Responses server

Set `AKERN_BASE_URL` to bypass the bundled proxy completely. Include the API
version in the URL. The model name goes to that server unchanged.

```bash
export AKERN_BASE_URL=http://localhost:4000/v1
export AKERN_MODEL=my-litellm-deployment
# Set AKERN_API_KEY if the server requires a bearer token.
akern
```

The server receives the whole context, including prior reasoning items and
command output. Use a trusted server. Unset `AKERN_BASE_URL` to go back to the
bundled proxy.

## Use the proxy on its own

`akern-proxy serve --port 8377` listens on `127.0.0.1`. Anyone on the machine
who can connect can use the configured accounts. It has no client authentication.

```bash
curl -N http://127.0.0.1:8377/v1/responses -H 'Content-Type: application/json' \
  -d '{"model":"claude/opus","input":"Hello","store":false,"stream":true}'
```

`GET /v1/models` asks every signed-in connection for its models and lists them as
`connection/model`, the names that `/v1/responses` takes. A `connections` field
gives the status of each connection, including those not signed in.

The [Python API](__init__.py) yields the same events as the SSE
stream. The HTTP server also accepts non-streaming requests.

```python
from akern_proxy import stream


async def ask():
    async for event in stream({"model": "claude/opus", "input": "Hello", "store": False}):
        if event["type"] == "response.output_text.delta":
            print(event["delta"], end="", flush=True)
        elif event["type"] == "error":
            raise RuntimeError(event["message"])
```

The proxy implements a stateless subset of [Open Responses](https://www.openresponses.org/specification).
Send the full input every turn. Append the response's output items in order,
then the results of any function calls. There is no stored conversation or
`previous_response_id`. The client runs the tools. Preserve opaque fields on
reasoning items so signed thinking and provider-specific details can be replayed.
The Claude backend uses the replay implementation from
[claude-proxy](https://github.com/wrongbad/claude-proxy) and starts a fresh CLI
process for each request.
