"""A stateless Responses request over HTTP. The base URL includes /v1."""

import json
import os

import httpx


async def stream(request):
    base = os.environ["AKERN_BASE_URL"].rstrip("/")
    key = os.environ.get("AKERN_API_KEY")
    headers = {"Authorization": f"Bearer {key}"} if key else {}
    try:
        async with (
            httpx.AsyncClient(timeout=httpx.Timeout(30, read=None)) as client,
            client.stream("POST", f"{base}/responses", json=request, headers=headers) as reply,
        ):
            if reply.is_error:
                body = (await reply.aread()).decode(errors="replace")
                try:
                    why = json.loads(body)["error"]["message"]
                except ValueError, TypeError, KeyError:
                    why = body or reply.reason_phrase
                yield {"type": "error", "message": why, "status": reply.status_code}
                return
            data = []
            async for line in reply.aiter_lines():
                if line.startswith("data:"):
                    data.append(line[5:].lstrip(" "))
                elif not line and data:
                    payload = "\n".join(data)
                    data.clear()
                    if payload == "[DONE]":
                        return
                    yield json.loads(payload)
    except httpx.TransportError as e:
        yield {"type": "error", "message": str(e) or type(e).__name__, "status": 503}


async def models():
    """The endpoint's model IDs, and the state of each connection if it is akern-proxy."""
    base = os.environ["AKERN_BASE_URL"].rstrip("/")
    key = os.environ.get("AKERN_API_KEY")
    headers = {"Authorization": f"Bearer {key}"} if key else {}
    async with httpx.AsyncClient(timeout=httpx.Timeout(45, connect=6)) as client:
        reply = (await client.get(f"{base}/models", headers=headers)).raise_for_status().json()
    names = [row["id"] for row in reply["data"]]
    names = [name for name in names if name.isprintable() and len(name) <= 512]
    return names, {c["name"]: c["status"] for c in reply.get("connections") or []}


class NoSignin(Exception):
    """The endpoint can't sign anyone in. It may be an older akern-proxy, or something else."""


class Denied(ValueError):
    """The proxy won't do this sign-in for a client."""


async def signin(method, id="", **body):
    """Have akern-proxy start, check, continue or cancel a sign-in. It keeps the credentials."""
    base = os.environ["AKERN_BASE_URL"].rstrip("/")
    key = os.environ.get("AKERN_API_KEY")
    headers = {"Authorization": f"Bearer {key}"} if key else {}
    async with httpx.AsyncClient(timeout=httpx.Timeout(45, connect=6)) as client:
        reply = await client.request(
            method, f"{base}/signins{id and '/' + id}", headers=headers, json=body or None
        )
    try:
        data = reply.json()
        why = data["error"]["message"] if reply.is_error else None
    except ValueError, TypeError, KeyError:
        if reply.status_code in (404, 405):
            raise NoSignin from None
        why = f"The proxy gave an unexpected answer (HTTP {reply.status_code})."
    if why is not None:
        raise (Denied if reply.status_code == 409 else ValueError)(why)
    return data
