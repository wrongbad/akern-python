"""Forward Responses requests to the selected connection only."""

import asyncio
import json
import time
from uuid import uuid4

import httpx

from . import oauth
from .bridge import ProviderError, failed


async def stream(request, name, connection):
    body = {**request}
    headers = {"Accept": "text/event-stream"}
    auth = connection.get("oauth")
    if auth:
        body.setdefault("instructions", "")
        if isinstance(body["input"], str):
            body["input"] = [{"role": "user", "content": body["input"]}]
        body.setdefault("include", ["reasoning.encrypted_content"])
        headers.update(
            originator="akern_proxy", session_id=body.get("prompt_cache_key") or str(uuid4())
        )
    if isinstance(body["input"], list):
        body["input"] = [
            i for i in body["input"] if not ("anthropic_thinking" in i or "chat_reasoning" in i)
        ]
    url = connection["base_url"].rstrip("/") + "/responses"
    refreshed = False
    async with httpx.AsyncClient(timeout=httpx.Timeout(30, read=None)) as client:
        while True:
            if auth:
                if not refreshed and auth.get("expires_at", float("inf")) <= time.time() + 60:
                    auth = await asyncio.to_thread(oauth.refresh, name, auth)
                    refreshed = True
                headers["ChatGPT-Account-Id"] = auth["account_id"]
                headers["Authorization"] = "Bearer " + auth["access_token"]
            elif connection.get("api_key"):
                headers["Authorization"] = "Bearer " + connection["api_key"]
            async with client.stream("POST", url, headers=headers, json=body) as response:
                if response.status_code == 401 and auth and not refreshed:
                    auth = await asyncio.to_thread(oauth.refresh, name, auth)
                    refreshed = True
                    continue
                if response.is_error:
                    message = (await response.aread()).decode(errors="replace")
                    raise failed(
                        f"Run akern-proxy login {name}" if response.status_code == 401 else message,
                        response.status_code,
                    )
                data = []
                async for line in response.aiter_lines():
                    if line.startswith("data:"):
                        data.append(line[5:].lstrip(" "))
                    elif not line and data:
                        payload = "\n".join(data)
                        data.clear()
                        if payload == "[DONE]":
                            break
                        event = json.loads(payload)
                        yield event
                        if event["type"] in (
                            "response.completed",
                            "response.failed",
                            "response.incomplete",
                            "error",
                        ):
                            return
                raise ProviderError("Responses stream ended without a reply")
