"""Local HTTP transport for the same stream used in process."""

import json
from contextlib import aclosing

from aiohttp import web

from . import models, signin, stream


def error(message, status):
    return web.json_response({"error": {"message": str(message)}}, status=status)


async def json_body(request):
    if request.content_type != "application/json" or "Origin" in request.headers:
        raise web.HTTPForbidden(text="Send JSON without an Origin header")
    body = await request.json()
    if not isinstance(body, dict):
        raise TypeError("expected a JSON object")
    return body


async def responses(request):
    try:
        body = await json_body(request)
    except (TypeError, ValueError) as e:
        return error(e, 400)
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
        return error(e, 500)


async def start_signin(request):
    try:
        body = await json_body(request)
        if not isinstance(name := body.get("connection"), str):
            raise TypeError("name a connection")
        return web.json_response((await signin.begin(name)).describe())
    except signin.Denied as e:
        return error(e, 409)
    except (TypeError, ValueError, OSError) as e:
        return error(e, 400)


async def continue_signin(request):
    """Look at a sign-in, send it the code from the provider's page, or cancel it."""
    if "Origin" in request.headers:
        raise web.HTTPForbidden(text="Send no Origin header")
    found = signin.find(request.match_info["id"])
    if not found:
        return error("This sign-in was canceled or replaced by a newer one.", 404)
    if request.method == "DELETE":
        await signin.cancel(found)
    elif request.method == "POST":
        try:
            code = (await json_body(request)).get("code")
            if not found.paste or not isinstance(code, str):
                raise TypeError("this sign-in takes no code" if not found.paste else "send a code")
            await found.send(code.strip())
        except (TypeError, ValueError) as e:
            return error(e, 400)
    return web.json_response(found.describe())


def app():
    server = web.Application(client_max_size=64 << 20)
    server.router.add_post("/v1/responses", responses)
    server.router.add_get("/v1/models", catalog)
    server.router.add_post("/v1/signins", start_signin)
    for method in ("GET", "POST", "DELETE"):
        server.router.add_route(method, "/v1/signins/{id}", continue_signin)
    server.on_cleanup.append(signin.close)
    return server


def serve(port):
    web.run_app(app(), host="127.0.0.1", port=port, handler_cancellation=True)
