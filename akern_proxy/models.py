"""Ask each connection which models it has. Nothing here names a model."""

import asyncio
import time

import httpx

from . import config

READY, SIGNED_OUT = "ready", "not signed in"
# ChatGPT leaves out models that are newer than the client asking. Every Codex release so far
# is 0.x, so this asks for all of them.
CODEX_VERSION = "0.999.0"


async def claude():
    """The Claude CLI says which models the account has as it starts. No model is asked anything."""
    from .claude.claude import Claude

    setup = dict(model="haiku", max_tokens=1, system="", tools=[], extra={}, betas="")
    process = Claude(setup)
    try:
        async with asyncio.timeout(20):
            await process.start()
            async for line in process.lines():
                match line:
                    case {"response": {"request_id": "initialize", "response": {"models": rows}}}:
                        return [row["value"] for row in rows if row["value"] != "default"]
    finally:
        await process.stop()
    return []


def usable(row):
    """Leave out what the provider itself marks as hidden or unable to call tools."""
    return (
        isinstance(row, dict)
        and row.get("visibility") not in ("hide", "hidden")
        and "tools" in (row.get("supported_parameters") or ["tools"])
        and isinstance(name := row.get("slug") or row.get("id"), str)
        and name.isprintable()
        and 0 < len(name) <= 240
    )


def age(row):
    created = row.get("created")
    return -created if isinstance(created, (int, float)) else 0


async def available(name):
    """The models of one connection, newest first where the provider gives dates."""
    entry = config.connection(name)
    if name == "claude":
        return await claude()
    headers, params = {}, {}
    url = entry["base_url"].rstrip("/")
    if auth := entry.get("oauth"):
        if auth.get("expires_at", float("inf")) <= time.time() + 60:
            from . import oauth

            auth = await asyncio.to_thread(oauth.refresh, name, auth)
        headers = {
            "Authorization": "Bearer " + auth["access_token"],
            "ChatGPT-Account-Id": auth["account_id"],
            "originator": "akern_proxy",
        }
        params["client_version"] = CODEX_VERSION
    elif entry["protocol"] == "anthropic":
        url += "/v1"
        headers = {"x-api-key": entry["api_key"], "anthropic-version": "2023-06-01"}
        params["limit"] = 1000
    elif key := entry.get("api_key"):
        headers["Authorization"] = "Bearer " + key
    async with httpx.AsyncClient(timeout=10) as client:
        response = await client.get(url + "/models", headers=headers, params=params)
        response.raise_for_status()
        data = response.json()
    rows = [row for row in data.get("models") or data.get("data") or [] if usable(row)]
    return list(dict.fromkeys(row.get("slug") or row["id"] for row in sorted(rows, key=age)))


async def connections():
    """Every connection, saved or built in, and whether it is signed in. Ready ones first."""
    saved = config.read()
    states = {}
    for name in [*saved, *config.BUILTINS]:
        if name == "claude":
            from .__main__ import claude_status

            signed_in = await asyncio.to_thread(claude_status) == "signed in"
        else:
            try:
                signed_in = bool(config.connection(name))
            except ValueError, KeyError:
                signed_in = False
        states[name] = READY if signed_in else SIGNED_OUT
    return dict(sorted(states.items(), key=lambda item: item[1] != READY))


async def catalog(partial=None):
    """All connections and their models, as an OpenAI model list with the connections added.

    One connection can take much longer than the rest. Meanwhile, partial holds the IDs so far.
    """
    states = await connections()
    ready = [name for name, state in states.items() if state == READY]

    async def ask(name):
        models = await available(name)
        if partial is not None:
            partial.extend(f"{name}/{model}" for model in models)
        return models

    found = await asyncio.gather(*map(ask, ready), return_exceptions=True)
    data = []
    for name, models in zip(ready, found, strict=True):
        if isinstance(models, BaseException):
            response = getattr(models, "response", models)
            expired = 401 in (getattr(models, "status", 0), getattr(response, "status_code", 0))
            # Other reasons could hold private details.
            states[name] = SIGNED_OUT if expired else "model list unavailable"
            continue
        data += [
            {"id": f"{name}/{model}", "object": "model", "created": 0, "owned_by": name}
            for model in models
        ]
    return {
        "object": "list",
        "data": data,
        "connections": [{"name": name, "status": state} for name, state in states.items()],
    }
