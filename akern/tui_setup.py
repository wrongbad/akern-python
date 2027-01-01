"""Interactive connection setup. Secrets never enter the conversation or its history."""

import asyncio
import hashlib
import os
from pathlib import Path
import re
import sys
import tempfile
from contextlib import suppress

ROWS = 10  # of a list, on screen at once
AGAIN, OTHER, TYPE = "Try again", "Choose another provider", "Type a model ID"


def clean(value):
    return re.sub(r"[\x00-\x08\x0b-\x1f\x7f-\x9f]", "�", str(value))


def note(message, color="ansicyan"):
    """Print a line between prompts. Print it now: while an editor is suspended,
    prompt_toolkit's own function would print it later, and out of order."""
    from prompt_toolkit.application import get_app_session
    from prompt_toolkit.renderer import print_formatted_text
    from prompt_toolkit.styles import default_ui_style

    print_formatted_text(get_app_session().output, [(color, clean(message) + "\n")], default_ui_style())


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


async def choose(label, options, *, manual=False, current=None, hints=None):
    """Pick with the arrows. Typing filters the list, a few rows of which are on screen.

    With manual, text that matches nothing can be used as it is.
    """
    from prompt_toolkit import Application
    from prompt_toolkit.key_binding import KeyBindings
    from prompt_toolkit.layout import HSplit, Layout, Window
    from prompt_toolkit.layout.controls import FormattedTextControl
    from prompt_toolkit.widgets import TextArea

    hints = hints or {}
    field = TextArea(prompt=f"{label}  › ", multiline=False, height=1, style="bold")
    keys = KeyBindings()
    index = options.index(current) if current in options else 0

    def rows():
        query = field.text.strip()
        return matches(options, query) or ([query] if manual and query else [])

    def reset(_):
        nonlocal index
        index = 0

    field.buffer.on_text_changed += reset

    def menu():
        items = rows()
        start = max(0, min(index - ROWS // 2, len(items) - ROWS))
        fragments = []
        for i, name in enumerate(items[start:start + ROWS], start):
            active = i == index
            text = clean(name) if name in options else f"Use “{clean(name)}” as typed"
            fragments.append(("bold ansicyan" if active else "",
                              ("  › " if active else "    ") + text))
            fragments.append(("ansibrightblack", f"  {hints[name]}\n" if name in hints else "\n"))
        if not items and options:
            fragments.append(("ansiyellow", "    No matches\n"))
        help_text = "↑↓ select · type to filter" if options else "type a model ID"
        help_text = f"  {help_text} · Enter confirm · Ctrl+C cancel"
        if manual and options:
            help_text += " · Alt+Enter use typed text"
        if len(items) > ROWS:
            help_text = f"  {index + 1}/{len(items)}{help_text}"
        fragments.append(("ansibrightblack", help_text))
        return fragments

    @keys.add("up")
    @keys.add("down")
    def move(event):
        nonlocal index
        index = (index + (1 if event.key_sequence[0].key == "down" else -1)) % max(1, len(rows()))

    @keys.add("pageup")
    @keys.add("pagedown")
    def page(event):
        nonlocal index
        step = ROWS if event.key_sequence[0].key == "pagedown" else -ROWS
        index = max(0, min(index + step, len(rows()) - 1))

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
    from akern_proxy import models

    return await models.available(name)


async def pick_model(label, options, problem, *, current=None, other=True):
    """Return a model, None to cancel, or what to do instead: AGAIN or OTHER."""
    if options:
        return await choose(label, options, manual=True, current=current)
    note(problem, "ansiyellow")
    actions = [AGAIN, *([OTHER] if other else []), TYPE]
    action = await choose("No models yet", actions)
    return await choose(label, [], manual=True) if action == TYPE else action


def show_link(url):
    """Print a link that stays whole when it wraps, so that a terminal can open or copy it."""
    from prompt_toolkit.application import get_app_session
    from prompt_toolkit.utils import get_cwidth

    output = get_app_session().output
    text = f"\033[36m{url}\033[0m"
    if os.environ.get("TERM") == "dumb" or "NO_COLOR" in os.environ:
        text = url
    elif get_cwidth(url) <= output.get_size().columns:
        text = f"\033[4;36m{url}\033[0m"
    else:
        # Some terminals can't click a wrapped link, but those that know this escape can.
        text = f"\033]8;;{url}\033\\{text}\033]8;;\033\\"
    output.write_raw(text + "\r\n\r\n")
    output.flush()


async def wait_for_signin(info, interval=2):
    """Show that the sign-in is under way until it ends. Returns how, or None if canceled."""
    import httpx
    from prompt_toolkit import Application
    from prompt_toolkit.key_binding import KeyBindings
    from prompt_toolkit.layout import HSplit, Layout, Window
    from prompt_toolkit.layout.controls import FormattedTextControl
    from prompt_toolkit.widgets import TextArea
    from .http import signin

    field = TextArea(prompt="Code from that page  › ", multiline=False, height=1, style="bold")
    keys = KeyBindings()
    problem, sent = "", False

    def status():
        if problem:
            return [("ansiyellow", f"  {clean(problem)}\n"), ("ansibrightblack", "  Ctrl+C cancel")]
        if sent:
            text = "Checking the code …"
        elif info["paste"]:
            text = "Paste the code, then Enter"
        else:
            text = "Waiting for you to finish in the browser …"
        return [("ansibrightblack", f"  {text} · Ctrl+C cancel")]

    @keys.add("enter")
    async def send(event):
        nonlocal problem, sent
        code = field.text.strip()
        if not info["paste"] or not code or sent:
            return
        problem, sent = "", True
        event.app.invalidate()
        try:
            await signin("POST", info["id"], code=code)
        except ValueError as exc:
            problem, sent = str(exc), False
            field.text = ""
        except httpx.HTTPError:
            problem, sent = "Could not reach the proxy. Press Enter to send the code again.", False

    @keys.add("c-c")
    @keys.add("c-d")
    def cancel(event):
        event.app.exit()

    window = Window(FormattedTextControl(status, focusable=True, show_cursor=False),
                    dont_extend_height=True, wrap_lines=True)
    layout = Layout(HSplit([field, window]) if info["paste"] else window)
    app = Application(layout=layout, key_bindings=keys, erase_when_done=True)

    async def watch():
        misses = 0
        while True:
            await asyncio.sleep(interval)
            try:
                latest = await signin("GET", info["id"])
                misses = 0
            except ValueError as exc:
                latest = {"state": "failed", "message": str(exc)}
            except httpx.HTTPError:
                if (misses := misses + 1) < 5:
                    continue
                latest = {"state": "failed", "message": "The proxy stopped answering."}
            if latest["state"] != "waiting":
                if app.is_running and not app.is_done:
                    app.exit(result=latest)
                return

    return await app.run_async(pre_run=lambda: app.create_background_task(watch()))


async def remote_login(name):
    """Sign in through the proxy, which keeps the login. True once done, None if given up."""
    import httpx
    from .http import Denied, NoSignin, signin

    while True:
        note(f"Signing in to {name} …", "ansibrightblack")
        try:
            info = await signin("POST", connection=name)
            if info["state"] == "waiting":
                if not re.fullmatch(r"https://[!-~]+", info["url"]):
                    raise ValueError("The proxy gave an invalid link.")
                note(f"Open this link in your browser to sign in to {name}:", "bold")
                show_link(info["url"])
                if info["code"]:
                    note(f"Enter this code there:  {info['code']}\n", "bold")
                try:
                    result = await wait_for_signin(info)
                finally:
                    # If it has ended, this only makes the proxy forget it.
                    with suppress(NoSignin, ValueError, httpx.HTTPError):
                        await signin("DELETE", info["id"])
                if result is None:
                    return None
                info = result
            if info["state"] == "done":
                note(info["message"] or f"✓ Signed in to {name}", "ansigreen")
                return True
            problem = info["message"]
        except NoSignin:
            problem = ("The model proxy that is running can't sign you in from here. If it is akern-proxy, "
                       "it is older than this akern:\n"
                       "  with nuthouse   rebuild the akern-proxy:dev image, then run nuthouse proxy restart\n"
                       "  otherwise       update akern-proxy and restart it")
        except Denied as exc:
            problem = (f"{exc}\n  nuthouse proxy login {name}    with nuthouse, on the host\n"
                       f"  akern-proxy login {name}       otherwise")
        except ValueError as exc:
            problem = str(exc)
        except httpx.HTTPError as exc:
            problem = f"Could not reach the proxy: {exc or type(exc).__name__}"
        note(problem, "ansiyellow")
        if await choose("Not signed in", [AGAIN, OTHER]) != AGAIN:
            return None


async def remote(current):
    """Choose from what the endpoint lists. If it is akern-proxy, it can also sign in."""
    import httpx
    from .http import models

    provider, _, model = current.partition("/")
    name = signed_in = None
    while True:
        note("Looking up models …", "ansibrightblack")
        problem, listed, states = "The endpoint lists no models.", [], {}
        try:
            listed, states = await models()
        except httpx.HTTPStatusError as exc:
            problem = f"The endpoint doesn't list its models (HTTP {exc.response.status_code})."
            if exc.response.status_code in (404, 405):
                problem += " If it is akern-proxy, update it."
        except httpx.TransportError as exc:
            problem = f"Could not reach the endpoint: {exc or type(exc).__name__}"
        except (ValueError, KeyError, TypeError, AttributeError):
            problem = "The endpoint's model list could not be read."
        if not states:
            picked = await pick_model("Model", listed, problem, current=current, other=False)
        else:
            hints = {name: state for name, state in states.items() if state != "ready"}
            if name not in states:
                name = await choose("Provider", list(states), current=provider, hints=hints)
            if not name:
                return
            if states[name] == "not signed in" and signed_in != name:
                if await remote_login(name):
                    signed_in = name
                else:
                    name = None
                continue
            problem = f"{name} gave no model list."
            options = [s.removeprefix(name + "/") for s in listed if s.startswith(name + "/")]
            picked = await pick_model(f"{name} model", options, problem,
                                      current=model if name == provider else None)
            if picked == OTHER:
                name = signed_in = None
            if picked and picked not in (AGAIN, OTHER):
                picked = f"{name}/{picked.removeprefix(name + '/')}"
        if picked not in (AGAIN, OTHER):
            return picked


async def configure(current="", *, force_login=False, pick=False):
    if os.environ.get("AKERN_BASE_URL"):
        provider, _, model = current.partition("/")
        if force_login and not (model and await remote_login(provider)):
            pick = True
        return current if current and not pick else await remote(current)

    from akern_proxy import config, models

    name, _, model = current.partition("/")
    previous = current.partition("/")
    while True:
        if not name or pick:
            states = await models.connections()
            hints = {key: state for key, state in states.items() if state != models.READY}
            name = await choose("Provider", list(states), manual=True, current=previous[0], hints=hints)
            if not name:
                return
            model = ""
        config.check_name(name)
        if force_login or not await connected(name):
            if not force_login and not await choose(f"{name} needs a login", ["Sign in"]):
                return
            if not await login(name):
                raise ValueError("Sign-in did not finish.")
            force_login = False
        while not model:
            note(f"Looking up models for {name} …", "ansibrightblack")
            problem, options = f"{name} lists no models.", []
            try:
                options = await catalog(name)
            except Exception:
                problem = f"Could not get the model list from {name}."
            picked = await pick_model(f"{name} model", options, problem,
                                      current=previous[2] if name == previous[0] else None)
            if picked is None:
                return
            if picked == OTHER:
                break
            if picked != AGAIN:
                model = picked
        if model:
            return f"{name}/{model}"
        pick = True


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
            action = await choose("Connection", [AGAIN, OTHER])
            if not action:
                return
            if action != AGAIN:
                current, options = "", {}
