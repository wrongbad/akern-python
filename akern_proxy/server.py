"""Local HTTP transport for the same stream used in process."""

import json
from contextlib import aclosing

from aiohttp import web

from . import models, stream


async def responses(request):
    if request.content_type != "application/json" or "Origin" in request.headers:
        raise web.HTTPForbidden(text="Send JSON without an Origin header")
    try:
        body = await request.json()
        if not isinstance(body, dict):
            raise TypeError("expected a JSON object")
    except (TypeError, ValueError) as e:
        return web.json_response({"error": {"message": str(e)}}, status=400)
    reply = None
    async with aclosing(stream(body)) as events:
        async for event in events:
            if event["type"] == "error" and reply is None:
                return web.json_response({"error": event}, status=event.get("status", 400))
            if not body.get("stream"):
                if event["type"] in (
                    "response.completed",
                    "response.incomplete",
                    "response.failed",
                ):
                    return web.json_response(event["response"])
                continue
            if reply is None:
                reply = web.StreamResponse(
                    headers={"Content-Type": "text/event-stream", "Cache-Control": "no-cache"}
                )
                await reply.prepare(request)
            await reply.write(f"event: {event['type']}\ndata: {json.dumps(event)}\n\n".encode())
    if reply is None:
        raise web.HTTPBadGateway(text="No response")
    await reply.write(b"data: [DONE]\n\n")
    return reply


async def catalog(request):
    if "Origin" in request.headers:
        raise web.HTTPForbidden(text="Send no Origin header")
    try:
        return web.json_response(await models.catalog())
    except (ValueError, OSError) as e:
        return web.json_response({"error": {"message": str(e)}}, status=500)


def app():
    server = web.Application(client_max_size=64 << 20)
    server.router.add_post("/v1/responses", responses)
    server.router.add_get("/v1/models", catalog)
    return server


def serve(port):
    web.run_app(app(), host="127.0.0.1", port=port, handler_cancellation=True)
