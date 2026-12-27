"""Translate between Responses items and the block-based backends."""

import json
import time
from uuid import uuid4


class ProviderError(Exception):
    def __init__(self, message, busy=False, status=None):
        super().__init__(message)
        self.status = status or (503 if busy else 400)


def failed(message, code):
    if isinstance(code, int):
        return ProviderError(message, status=code)
    return ProviderError(
        message,
        code
        in (
            "rate_limit_error",
            "rate_limit_exceeded",
            "overloaded_error",
            "api_error",
            "server_error",
        ),
    )


def blocks(content):
    if isinstance(content, str):
        return [{"type": "text", "text": content}]
    out = []
    for part in content:
        match part["type"]:
            case "input_text" | "output_text":
                out.append({"type": "text", "text": part["text"]})
            case "refusal":
                out.append({"type": "text", "text": part["refusal"]})
            case "input_image":
                url = part["image_url"]
                if url.startswith("data:"):
                    mime, data = url[5:].split(";base64,", 1)
                    source = {"type": "base64", "media_type": mime, "data": data}
                else:
                    source = {"type": "url", "url": url}
                out.append({"type": "image", "source": source})
            case _:
                raise ValueError(f"unsupported content: {part['type']}")
    return out


def translate(request, backend):
    messages = []

    def append(role, content):
        if not messages or role != messages[-1]["role"]:
            messages.append({"role": role, "content": []})
        messages[-1]["content"].extend(content)
        return messages[-1]

    instructions = request.get("instructions") or ""
    items = request["input"]
    if isinstance(items, str):
        items = [{"role": "user", "content": items}]
    for item in items:
        match item.get("type", "message"):
            case "message":
                role = item["role"]
                if role in ("system", "developer") and not messages:
                    instructions += ("\n" if instructions else "") + "\n".join(
                        p["text"] for p in blocks(item["content"])
                    )
                elif role in ("user", "assistant"):
                    parts = blocks(item["content"])
                    if (
                        role == "user"
                        and messages
                        and messages[-1]["role"] == "user"
                        and any(b["type"] != "tool_result" for b in messages[-1]["content"])
                    ):
                        messages.append({"role": role, "content": parts})
                    else:
                        append(role, parts)
                else:
                    raise ValueError(f"unsupported role: {role}")
            case "function_call":
                raw = item["arguments"]
                if backend == "chat":
                    args = {"arguments": raw}
                else:
                    args = {"input": json.loads(raw)}
                append(
                    "assistant",
                    [{"type": "tool_use", "name": item["name"], "id": item["call_id"], **args}],
                )
            case "function_call_output":
                append(
                    "user",
                    [
                        {
                            "type": "tool_result",
                            "tool_use_id": item["call_id"],
                            "content": blocks(item["output"]),
                        }
                    ],
                )
            case "reasoning":
                # Only replay a backend's own opaque state, never arbitrary message fields.
                if backend == "chat" and "chat_reasoning" in item:
                    fields = item["chat_reasoning"]
                    append("assistant", [])["openai"] = {
                        k: fields[k]
                        for k in ("reasoning", "reasoning_content", "reasoning_details")
                        if k in fields
                    }
                elif backend != "chat" and "anthropic_thinking" in item:
                    block = item["anthropic_thinking"]
                    if block["type"] not in ("thinking", "redacted_thinking"):
                        raise ValueError("invalid thinking block")
                    append("assistant", [block])
            case _:
                raise ValueError(f"unsupported input item: {item['type']}")
    tools = []
    for t in request.get("tools") or []:
        if t["type"] != "function":
            raise ValueError("only function tools are supported")
        tools.append(
            {
                "name": t["name"],
                "description": t.get("description") or "",
                "input_schema": t["parameters"],
            }
        )
    return {
        "model": request["model"],
        "messages": messages,
        "tools": tools,
        "system": instructions,
        "effort": (request.get("reasoning") or {}).get("effort"),
        "max_tokens": request.get("max_output_tokens"),
    }


def item_for(block):
    match block["type"]:
        case "text":
            return {
                "type": "message",
                "role": "assistant",
                "content": [{"type": "output_text", "annotations": [], "text": block["text"]}],
            }
        case "tool_use":
            args = (
                block["arguments"]
                if "arguments" in block
                else json.dumps(block["input"], separators=(",", ":"))
            )
            return {
                "type": "function_call",
                "call_id": block["id"],
                "name": block["name"],
                "arguments": args,
            }
        case "thinking" | "redacted_thinking":
            return {"type": "reasoning", "summary": [], "anthropic_thinking": block}
        case "chat_reasoning":
            return {"type": "reasoning", "summary": [], "chat_reasoning": block["fields"]}
        case _:
            raise ValueError(f"unsupported output block: {block['type']}")


def usage(counts):
    read, written = counts.get("cache_read", 0), counts.get("cache_write", 0)
    total = counts["input"] + read + written
    return {
        "input_tokens": total,
        "input_tokens_details": {"cached_tokens": read, "cache_write_tokens": written},
        "output_tokens": counts["output"],
        "output_tokens_details": {"reasoning_tokens": 0},
        "total_tokens": total + counts["output"],
    }


async def events(request, source):
    """Backends emit block starts, text deltas and finalized blocks, in order."""
    seq = 0
    output = []
    response = {
        "id": "resp_" + uuid4().hex,
        "object": "response",
        "created_at": int(time.time()),
        "model": request["model"],
        "status": "in_progress",
        "output": [],
        "usage": None,
        "error": None,
        "incomplete_details": None,
        "tools": request.get("tools", []),
        "tool_choice": "auto",
        "parallel_tool_calls": True,
    }

    def event(kind, **fields):
        nonlocal seq
        seq += 1
        return {"type": "response." + kind, "sequence_number": seq - 1, **fields}

    current = None
    async for piece in source:
        if seq == 0:
            yield event("created", response=response)
            yield event("in_progress", response=response)
        kind = piece["type"]
        if kind == "result":
            if current:
                raise ValueError("unfinished output item")
            reason = {"max_tokens": "max_output_tokens", "refusal": "content_filter"}.get(
                piece["stop"]
            )
            if piece["stop"] not in ("end_turn", "tool_use", "stop_sequence") and not reason:
                raise ValueError(f"unsupported stop: {piece['stop']}")
            status = "incomplete" if reason else "completed"
            final = {
                **response,
                "status": status,
                "output": output,
                "usage": usage(piece["usage"]),
                "context_window": piece.get("limit"),
                "incomplete_details": {"reason": reason} if reason else None,
            }
            yield event(status, response=final)
            return
        index = len(output)
        if current is None:
            item = piece["item"]
            prefix = {"message": "msg", "reasoning": "rs", "function_call": "fc"}[item["type"]]
            current = {
                "id": prefix + "_" + uuid4().hex,
                "status": "in_progress",
                "type": item["type"],
            }
            if prefix == "msg":
                current.update(role="assistant", content=[])
            elif prefix == "rs":
                current.update(summary=[])
            else:
                current.update(call_id=item["call_id"], name=item["name"], arguments="")
            yield event("output_item.added", output_index=index, item=current)
            at = {"output_index": index, "item_id": current["id"]}
            if prefix == "msg":
                yield event(
                    "content_part.added",
                    **at,
                    content_index=0,
                    part={"type": "output_text", "text": "", "annotations": []},
                )
        if kind == "delta":
            yield event("output_text.delta", **at, content_index=0, delta=piece["text"])
        elif kind == "done":
            item = {**current, **piece["item"], "status": "completed"}
            if item["type"] == "message":
                part = item["content"][0]
                yield event("output_text.done", **at, content_index=0, text=part["text"])
                yield event("content_part.done", **at, content_index=0, part=part)
            if item["type"] == "function_call":
                yield event("function_call_arguments.delta", **at, delta=item["arguments"])
                yield event(
                    "function_call_arguments.done",
                    **at,
                    arguments=item["arguments"],
                    name=item["name"],
                )
            yield event("output_item.done", output_index=index, item=item)
            output.append(item)
            current = None
    raise ProviderError("the stream ended without a reply")
