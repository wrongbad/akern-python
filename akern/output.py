"""Output: what a call printed, as the model sees it. Text is text, up to a
limit; an image is an image; anything else is only named, with the file it is
in, as its bytes would say nothing. The first line is always how it ended.
"""

import base64
import re
from pathlib import Path

from .events import Base64, Image, Text

LIMIT = 100_000  # bytes of text shown; all of it is in the file
IMAGE_LIMIT = 3_000_000  # bytes of an image shown
KINDS = {  # media types, by a file's first bytes
    "image/png": rb"\x89PNG\r\n\x1a\n",
    "image/jpeg": rb"\xff\xd8\xff",
    "image/gif": rb"GIF8[79]a",
    "image/webp": rb"(?s)RIFF....WEBP",
}


def show(file: Path, status: str) -> list[Text | Image]:
    size = file.stat().st_size
    with file.open("rb") as f:
        start = f.read(LIMIT)
    if kind := media_type(start):
        if status != "exit 0":
            return named(file, status, f"{size} bytes of {kind}, not shown: the command failed, so errors may be in it")
        if size > IMAGE_LIMIT:
            return named(file, status, f"{size} bytes of {kind}, not shown: the limit is {IMAGE_LIMIT}")
        data = base64.b64encode(file.read_bytes()).decode()
        return [Text(text=f"[{status}]\n[{kind}, {size} bytes]"),
                Image(source=Base64(type="base64", media_type=kind, data=data))]
    text = start.decode(errors="replace")
    if binary(text):
        return named(file, status, f"{size} bytes, not text, not shown")
    cut = f"; cut at {LIMIT} of {size} bytes, all of it in {file}" if size > LIMIT else ""
    return [Text(text=f"[{status}{cut}]\n{text}")]


def named(file: Path, status: str, what: str) -> list[Text | Image]:
    return [Text(text=f"[{status}]\n[{what}. It is in {file}]")]


def media_type(start: bytes) -> str | None:
    return next((kind for kind, magic in KINDS.items() if re.match(magic, start)), None)


def binary(text: str) -> bool:
    """A NUL, or much that is not UTF-8. A stray byte or two is still text: a log
    with a name in Latin-1, or a character the limit cut in half."""
    return "\0" in text or text.count("\ufffd") * 8 > len(text)
