"""What a call printed, as the model sees it."""

import pytest

from akern.events import Text
from akern.output import media_type, show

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


@pytest.mark.parametrize("data", [b"\x7fELF\x02\0\0", bytes(range(128, 256)), "text".encode("utf-16")])
def test_binary_is_named(shown, tmp_path, data):
    assert shown(data) == [Text(text=f"[exit 0]\n[{len(data)} bytes, not text, not shown. It is in {tmp_path / 'out'}]")]


def test_image(shown):
    text, image = shown(PNG)
    assert text.text == "[exit 0]\n[image/png, 8 bytes]" and image.url == "data:image/png;base64,iVBORw0KGgo="
