"""Output: what a call printed, as the model sees it. Text is text, all of it; an
image is an image; anything else is only named, with the file it is in, as its
bytes would say nothing. The first line is always how it ended.

What is too much for the model is not judged here: the provider rejects it, and
the context goes back (context.py).
"""

import base64
import re
from pathlib import Path

from .events import Base64, Image, Text

KINDS = {  # media types, by a file's first bytes
    "image/png": rb"\x89PNG\r\n\x1a\n",
    "image/jpeg": rb"\xff\xd8\xff",
    "image/gif": rb"GIF8[79]a",
    "image/webp": rb"(?s)RIFF....WEBP",
}


def show(file: Path, status: str) -> list[Text | Image]:
    output = file.read_bytes()
    if kind := media_type(output):
        data = base64.b64encode(output).decode()
        return [Text(text=f"[{status}]\n[{kind}, {len(output)} bytes]"),
                Image(source=Base64(type="base64", media_type=kind, data=data))]
    text = output.decode(errors="replace")
    if binary(text):
        text = f"[{len(output)} bytes, not text, not shown. It is in {file}]"
    return [Text(text=f"[{status}]\n{text}")]


def media_type(output: bytes) -> str | None:
    return next((kind for kind, magic in KINDS.items() if re.match(magic, output)), None)


def binary(text: str) -> bool:
    """A NUL, or much that is not UTF-8. A stray byte or two is still text: a log
    with a name in Latin-1, say."""
    return "\0" in text or text.count("\ufffd") * 8 > len(text)
