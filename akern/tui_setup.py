"""Interactive connection setup. Secrets never enter the conversation or its history."""

import asyncio
import hashlib
import os
from pathlib import Path
import re
import sys
import tempfile
import time


def clean(value):
    return re.sub(r"[\x00-\x08\x0b-\x1f\x7f-\x9f]", "�", str(value))


def note(message, color="ansicyan"):
    from prompt_toolkit import print_formatted_text
    from prompt_toolkit.formatted_text import FormattedText

    print_formatted_text(FormattedText([(color, clean(message))]))


def preference():
    root = Path(os.environ.get("XDG_CONFIG_HOME") or Path.home() / ".config")
    if not root.is_absolute():
        raise ValueError("XDG_CONFIG_HOME must be absolute")
    endpoint = os.environ.get("AKERN_BASE_URL")
    key = hashlib.sha256(endpoint.encode()).hexdigest() if endpoint else "local"
    return root / "akern" / f"model-{key}"


def default_model():
    if model := os.environ.get("AKERN_MODEL", "").strip():
        return model
    try:
        return preference().read_text().strip()
    except FileNotFoundError:
        return ""


def remember(model):
    file = preference()
    file.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", dir=file.parent, delete=False) as tmp:
        tmp.write(model + "\n")
    os.replace(tmp.name, file)


def matches(options, query):
    words = query.casefold().split()
    found = [s for s in options if all(w in s.casefold() for w in words)]
    if words:
        found.sort(key=lambda s: (not s.casefold().startswith(words[0]), len(s)))
    return found


async def choose(label, options, *, manual=False):
    """Search locally, keeping only a few suggestions on screen."""
    from prompt_toolkit import Application
    from prompt_toolkit.key_binding import KeyBindings
    from prompt_toolkit.layout import HSplit, Layout, Window
    from prompt_toolkit.layout.controls import FormattedTextControl
    from prompt_toolkit.widgets import TextArea

    field = TextArea(prompt=f"{label}  › ", multiline=False, height=1, style="bold")
    keys = KeyBindings()
    index = 0

    def rows():
        query = field.text.strip()
        items = matches(options, query)
        if manual and query and query not in items:
            items.append(query)
        return items

    def reset(_):
        nonlocal index
        index = 0

    field.buffer.on_text_changed += reset

    def menu():
        items = rows()
        start = max(0, index - 4)
        fragments = []
        for i, name in enumerate(items[start:start + 6], start):
            active = i == index
            fragments.append(("bold ansicyan" if active else "",
                              ("  › " if active else "    ") + clean(name) + "\n"))
        help_text = "  ↑↓ select · Enter confirm · Ctrl+C cancel"
        if manual:
            help_text += " · Alt+Enter use typed ID"
        fragments.append(("ansibrightblack", help_text))
        return fragments

    @keys.add("up")
    @keys.add("down")
    def move(event):
        nonlocal index
        index = (index + (1 if event.key_sequence[0].key == "down" else -1)) % max(1, len(rows()))

    @keys.add("enter")
    def select(event):
        if items := rows():
            event.app.exit(result=items[index])

    @keys.add("escape", "enter")
    def exact(event):
        if manual and field.text.strip():
            event.app.exit(result=field.text.strip())

    @keys.add("c-c")
    @keys.add("c-d")
    def cancel(event):
        event.app.exit()

    menu_window = Window(FormattedTextControl(menu), dont_extend_height=True)
    layout = Layout(HSplit([field, menu_window]), focused_element=field)
    return await Application(layout=layout, key_bindings=keys, erase_when_done=True).run_async()


async def login(name):
    # Delegate to the existing interactive device flow or getpass prompt.
    # No API keys in command arguments, history, model preferences or session files.
    note(f"Signing in to {name} …")
    child = await asyncio.create_subprocess_exec(
        sys.executable, "-I", "-m", "akern_proxy", "login", name,
        env={**os.environ, "AKERN_TUI_LOGIN": "1"},
    )
    try:
        return await child.wait() == 0
    finally:
        if child.returncode is None:
            child.terminate()
            await child.wait()


async def connected(name):
    from akern_proxy import config

    if name == "claude":
        from akern_proxy.__main__ import claude_status
        return await asyncio.to_thread(claude_status) == "signed in"
    try:
        config.connection(name)
    except ValueError as exc:
        if str(exc).startswith("Run akern-proxy login "):
            return False
        raise
    return True


async def catalog(name):
    """Use the selected connection only. Discovery is best effort."""
    import httpx
    from akern_proxy import config

    entry = config.connection(name)
    if name == "claude":
        return ["opus", "sonnet", "haiku"]
    headers = {}
    params = {}
    url = entry["base_url"].rstrip("/")
    if auth := entry.get("oauth"):
        if auth.get("expires_at", float("inf")) <= time.time() + 60:
            from akern_proxy import oauth
            auth = await asyncio.to_thread(oauth.refresh, name, auth)
        headers = {"Authorization": "Bearer " + auth["access_token"],
                   "ChatGPT-Account-Id": auth["account_id"], "originator": "akern_proxy"}
        params["client_version"] = "0.1.0"
    elif entry["protocol"] == "anthropic":
        url += "/v1"
        headers = {"x-api-key": entry["api_key"], "anthropic-version": "2023-06-01"}
    elif key := entry.get("api_key"):
        headers["Authorization"] = "Bearer " + key
    async with httpx.AsyncClient(timeout=6) as client:
        response = await client.get(url + "/models", headers=headers, params=params)
        response.raise_for_status()
        data = response.json()
    rows = data.get("models", data.get("data", []))
    return list(dict.fromkeys(
        model for row in rows if isinstance(row, dict)
        and row.get("visibility") not in ("hide", "hidden")
        and isinstance(model := row.get("slug") or row.get("id"), str)
        and model.isprintable() and len(model) <= 240
    ))


async def configure(current="", *, force_login=False, pick=False):
    if os.environ.get("AKERN_BASE_URL"):
        if not pick and current:
            return current
        note("Remote Responses endpoint · enter the model ID your endpoint accepts.")
        return await choose("Model", [current] if current else [], manual=True)

    from akern_proxy import config

    name, _, model = current.partition("/")
    if not name or pick:
        names = list(dict.fromkeys([*config.read(), *config.BUILTINS]))
        if name in names:
            names.remove(name)
            names.insert(0, name)
        name = await choose("Connection", names, manual=True)
        if not name:
            return
        model = ""
    config.check_name(name)
    if force_login or not await connected(name):
        if not force_login and not await choose(f"{name} needs a login", ["Sign in"]):
            return
        if not await login(name):
            raise ValueError("Sign-in did not finish.")
    if not model:
        note(f"Looking up models for {name} …", "ansibrightblack")
        try:
            options = await catalog(name)
        except Exception:
            note("Model list unavailable. Enter a model ID directly.", "ansiyellow")
            options = []
        model = await choose(f"{name} model", options, manual=True)
        if not model:
            return
    return f"{name}/{model}"


async def setup(current="", **options):
    while True:
        try:
            model = await configure(current, **options)
            if not model:
                return
            if not model.isprintable() or len(model) > 512:
                raise ValueError("Use a single-line model ID.")
            if model != current:
                try:
                    remember(model)
                except OSError:
                    note("Using this model for this session only. Could not save preferences.", "ansiyellow")
            return model
        except (ValueError, OSError, KeyError) as exc:
            note(str(exc), "ansiyellow")
            action = await choose("Connection", ["Try again", "Choose another provider"])
            if not action:
                return
            if action != "Try again":
                current, options = "", {}
