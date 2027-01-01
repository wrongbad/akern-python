"""Sign-ins started over HTTP, for a client that has no other way to reach the proxy.

The proxy talks to the provider and keeps the tokens. The client gets a link, and a code
to show or a field to fill in. The client may be an agent, so a sign-in can add a login
that is missing or renew one, but never change whose account an existing login uses.
"""

import asyncio
import os
import re
import secrets
import threading
from contextlib import suppress
from urllib.parse import urlsplit

import httpx

from . import config, oauth

MINUTES = 15
WAITING, DONE, FAILED = "waiting", "done", "failed"
SWITCH = "To switch accounts, sign in where the proxy runs."
CLAUDE_SITES = ("claude.ai", "claude.com", "platform.claude.com")

current = {}  # by connection: its latest sign-in


class Denied(ValueError):
    """This connection can't be signed in from a client."""


class Signin:
    """Waits for the provider in a task. Only the client that started it knows its ID."""

    paste = False  # whether the client has to send back a code

    def __init__(self, name):
        self.name, self.id = name, secrets.token_urlsafe(24)
        self.url = self.code = None
        self.state, self.message = WAITING, ""
        self.task = None

    async def start(self):
        opened = asyncio.get_running_loop().create_future()
        self.task = asyncio.create_task(self.run(opened))
        await asyncio.wait([opened, self.task], return_when=asyncio.FIRST_COMPLETED)
        opened.cancel()

    async def run(self, opened):
        try:
            async with asyncio.timeout(MINUTES * 60):
                await self.work(opened)
            self.state = DONE
        except TimeoutError:
            self.state, self.message = FAILED, "The sign-in link expired."
        except FileNotFoundError:
            self.state, self.message = FAILED, "The Claude CLI is not installed with the proxy."
        except (httpx.HTTPError, OSError, KeyError, TypeError) as e:
            # The details could hold something private.
            self.state = FAILED
            self.message = f"The provider could not complete the sign-in ({type(e).__name__})."
        except ValueError as e:
            self.state, self.message = FAILED, str(e)

    async def stop(self):
        if self.task:
            self.task.cancel()
            await asyncio.wait([self.task])

    def describe(self):
        return {
            "id": self.id,
            "connection": self.name,
            "state": self.state,
            "message": self.message,
            "url": self.url,
            "code": self.code,
            "paste": self.paste,
        }


class ChatGPT(Signin):
    async def work(self, opened):
        loop, stopped = asyncio.get_running_loop(), threading.Event()

        def show(url, code):
            self.url, self.code = url, code
            loop.call_soon_threadsafe(lambda: opened.done() or opened.set_result(None))

        def pause(seconds):
            if stopped.wait(seconds):
                raise ValueError("Sign-in canceled.")

        def whole():
            tokens = oauth.device_login(show, pause)
            with config.edit() as entries:
                if stopped.is_set():
                    raise ValueError("Sign-in canceled.")
                saved = entries.get(self.name, {})
                if saved and saved.get("auth") != "oauth":
                    raise ValueError("Connection changed while signing in. Please try again.")
                owner = (saved.get("oauth") or {}).get("account_id")
                if owner and owner != tokens["account_id"]:
                    raise ValueError(f"That is a different ChatGPT account. {SWITCH}")
                entries[self.name] = {**config.BUILTINS["chatgpt"], "oauth": tokens}

        try:
            await asyncio.to_thread(whole)
        finally:
            stopped.set()


class Claude(Signin):
    """The Claude CLI signs itself in. It prints a link, then reads the code from that page."""

    paste = True

    async def work(self, opened):
        from . import anthropic
        from .claude.claude import DROPPED

        process = self.process = await asyncio.create_subprocess_exec(
            "claude",
            "auth",
            "login",
            env={k: v for k, v in os.environ.items() if k not in DROPPED},
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.STDOUT,
        )
        text = ""
        try:
            while chunk := await process.stdout.read(4096):
                text = (text + chunk.decode(errors="replace"))[-16384:]
                found = re.search(r"https://[^\s\x00-\x1f\x7f]+(?=\s)", text)
                if found and not self.url:
                    if urlsplit(found[0]).hostname not in CLAUDE_SITES:
                        raise ValueError("The Claude CLI gave an unexpected link.")
                    self.url = found[0]
                    opened.done() or opened.set_result(None)
            if await process.wait():
                why = re.search(r"Couldn't log in: ([^\n]+)", text)
                raise ValueError(why[1].strip() if why else "Claude did not accept the sign-in.")
            anthropic.account = None  # it holds the profile of the login before this one
        finally:
            if process.returncode is None:
                with suppress(ProcessLookupError):
                    process.terminate()
                try:
                    await asyncio.wait_for(process.wait(), 3)
                except TimeoutError:
                    process.kill()
                    await process.wait()

    async def send(self, code):
        if not re.fullmatch(r"[\w.~-]{1,2048}#[\w.~-]{1,2048}", code, re.ASCII):
            raise ValueError(
                "That isn't the full code. Copy all of it, including the # in the middle."
            )
        if self.state == WAITING:
            with suppress(ConnectionError):  # it has ended, and the state will say why
                self.process.stdin.write(code.encode() + b"\n")
                await self.process.stdin.drain()


async def begin(name):
    """Start a sign-in, in place of an unfinished one for the same connection."""
    config.check_name(name)
    if name == "claude":
        from .__main__ import claude_status

        if await asyncio.to_thread(claude_status) == "signed in":
            # It can't say beforehand whose account a new sign-in is for, so leave this one.
            done = Claude(name)
            done.state, done.message = DONE, f"claude is already signed in. {SWITCH}"
            return done
        fresh = Claude(name)
    else:
        entry = config.read().get(name) or config.BUILTINS.get(name)
        if not entry:
            raise Denied(f"There is no connection named {name}.")
        if entry.get("auth") != "oauth":
            raise Denied(
                f"{name} uses an API key. Commands that the agent runs could read a key typed "
                "here, so add it where the proxy runs."
            )
        fresh = ChatGPT(name)
    old, current[name] = current.get(name), fresh
    if old:
        await old.stop()
    await fresh.start()
    return fresh


def find(id):
    return next((s for s in current.values() if s.id == id), None)


async def cancel(signin):
    if current.get(signin.name) is signin:
        del current[signin.name]
    await signin.stop()


async def close(_=None):
    for signin in list(current.values()):
        await cancel(signin)
