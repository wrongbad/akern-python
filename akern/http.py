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
