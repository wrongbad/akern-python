"""Private, CLI-managed connections. Serialize updates across agents and subagents."""

import fcntl
import os
import re
import stat
import tempfile
import tomllib
from contextlib import contextmanager
from pathlib import Path
from urllib.parse import urlsplit

import tomli_w

CHATGPT = "https://chatgpt.com/backend-api/codex"
BUILTINS = {
    "chatgpt": {"protocol": "responses", "base_url": CHATGPT, "auth": "oauth"},
    "openai": {"protocol": "responses", "base_url": "https://api.openai.com/v1"},
    "openrouter": {"protocol": "chat", "base_url": "https://openrouter.ai/api/v1"},
    "anthropic": {"protocol": "anthropic", "base_url": "https://api.anthropic.com"},
    "claude": {"protocol": "claude"},
}


def path():
    root = Path(os.getenv("XDG_CONFIG_HOME") or "~/.config").expanduser()
    if not root.is_absolute():
        raise ValueError("XDG_CONFIG_HOME must be absolute")
    return root / "akern-proxy" / "config.toml"


def read():
    file = path()
    try:
        with file.open("rb") as stream:
            mode = os.fstat(stream.fileno()).st_mode
            if not stat.S_ISREG(mode) or mode & 0o077:
                raise ValueError(f"Expected a private config file. Run chmod 600 {file}")
            data = tomllib.load(stream)
    except FileNotFoundError:
        return {}
    except tomllib.TOMLDecodeError:
        raise ValueError(f"Invalid TOML in {file}") from None
    if data.keys() - {"connections"} or not isinstance(data.get("connections"), dict):
        raise ValueError(f"Expected [connections] in {file}")
    return data["connections"]


@contextmanager
def edit():
    file = path()
    file.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    # Lock a stable inode. The config itself is replaced on each successful write.
    with file.with_suffix(".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        connections = read()
        yield connections
        fd, name = tempfile.mkstemp(dir=file.parent)
        try:
            with os.fdopen(fd, "wb") as tmp:
                tomli_w.dump({"connections": connections}, tmp)
                tmp.flush()
                os.fsync(tmp.fileno())
            os.replace(name, file)
        finally:
            Path(name).unlink(missing_ok=True)


def check_name(name):
    if not re.fullmatch(r"[a-zA-Z0-9_-]+", name):
        raise ValueError("Use letters, digits, underscores or hyphens in connection names")


def endpoint(protocol, url):
    if protocol not in ("responses", "chat", "anthropic"):
        raise ValueError("Choose responses, chat or anthropic")
    parsed = urlsplit(url)
    if (
        parsed.scheme not in ("http", "https")
        or not parsed.hostname
        or parsed.username is not None
        or parsed.query
        or parsed.fragment
        or any(c.isspace() for c in url)
    ):
        raise ValueError("Use an HTTP(S) base URL without credentials, query or fragment")
    return {"protocol": protocol, "base_url": url.rstrip("/")}


def connection(name):
    check_name(name)
    if name == "claude":
        return BUILTINS[name]
    entry = read().get(name)
    if not entry:
        raise ValueError(f"Run akern-proxy login {name}")
    protocol, base = entry["protocol"], entry["base_url"]
    endpoint(protocol, base)
    if entry.get("auth") == "oauth":
        if protocol != "responses" or base != CHATGPT or "api_key" in entry:
            raise ValueError("ChatGPT OAuth requires the ChatGPT endpoint")
        if not entry.get("oauth"):
            raise ValueError(f"Run akern-proxy login {name}")
    elif "oauth" in entry or base == CHATGPT:
        raise ValueError("Use a ChatGPT OAuth connection")
    elif entry.get("api_key"):
        if entry.get("key_url") != base:
            raise ValueError(f"Endpoint changed. Run akern-proxy login {name}")
    elif entry.get("auth") != "none" or protocol == "anthropic":
        raise ValueError(f"Run akern-proxy login {name}")
    return entry
