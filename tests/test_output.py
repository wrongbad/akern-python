"""What a call printed, as the model sees it."""

import pytest

from akern.events import Image, Text
from akern.output import IMAGE_LIMIT, LIMIT, media_type, show

PNG = b"\x89PNG\r\n\x1a\n"


@pytest.fixture
def shown(tmp_path):
    def go(data: bytes, status: str = "exit 0"):
        (tmp_path / "out").write_bytes(data)
        return show(tmp_path / "out", status)
    return go


@pytest.mark.parametrize("start, kind", [
    (PNG + b"...", "image/png"), (b"\xff\xd8\xff\xe0", "image/jpeg"), (b"GIF89a", "image/gif"),
    (b"RIFF\n\0\0\0WEBPVP8 ", "image/webp"), (b"RIFF\n\0\0\0WAVEfmt ", None), (b"see \x89PNG", None), (b"", None)])
def test_media_type(start, kind):
    assert media_type(start) == kind


@pytest.mark.parametrize("data, text", [
    (b"", ""), ("naïve ✓\n".encode(), "naïve ✓\n"),
    (b"a log by Jos\xe9, and more of it\n", "a log by Jos\ufffd, and more of it\n")])
def test_text(shown, data, text):
    assert shown(data) == [Text(text="[exit 0]\n" + text)]


def test_text_cut_inside_a_character(shown):
    [text] = shown(b"x" * (LIMIT - 1) + "é".encode())
    assert text.text.startswith(f"[exit 0; cut at {LIMIT} of {LIMIT + 1} bytes") and "xxx" in text.text


@pytest.mark.parametrize("data", [b"\x7fELF\x02\0\0", bytes(range(128, 256)), "text".encode("utf-16")])
def test_binary_is_named(shown, tmp_path, data):
    assert shown(data) == [Text(text=f"[exit 0]\n[{len(data)} bytes, not text, not shown. It is in {tmp_path / 'out'}]")]


def test_image(shown):
    text, image = shown(PNG)
    assert text.text == "[exit 0]\n[image/png, 8 bytes]" and image.url == "data:image/png;base64,iVBORw0KGgo="
    assert isinstance(shown(PNG.ljust(IMAGE_LIMIT, b"\0"))[1], Image)
    [big] = shown(PNG.ljust(IMAGE_LIMIT + 1, b"\0"))
    assert "not shown: the limit is" in big.text
    [failed] = shown(PNG, "exit 1")
    assert failed.text.startswith("[exit 1]\n[8 bytes of image/png, not shown: the command failed")
