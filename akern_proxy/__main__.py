"""Manage named connections or serve the proxy on localhost."""

import argparse
import getpass
import json
import os
import subprocess
import sys

import httpx

from . import config, oauth


def login(args):
    name = (
        args.name
        or input(
            "Connection (chatgpt, openai, openrouter, anthropic, claude or a new name): "
        ).strip()
    )
    config.check_name(name)
    previous = config.read().get(name)
    entry = config.BUILTINS.get(name) or previous
    if name == "claude":
        return subprocess.run(["claude", "auth", "login"], check=False).returncode
    if entry is None:
        protocol = (
            input("Protocol [responses/chat/anthropic/chatgpt] (responses): ").strip()
            or "responses"
        )
        if protocol == "chatgpt":
            entry = config.BUILTINS["chatgpt"]
        else:
            entry = config.endpoint(protocol, input("Base URL: ").strip())
    if entry.get("auth") == "oauth":
        print(f"Signing in to ChatGPT for {name}")
        tokens = oauth.login(browser=False) if getattr(args, "no_browser", False) else oauth.login()
        fresh = {**config.BUILTINS["chatgpt"], "oauth": tokens}
    else:
        fresh = config.endpoint(entry["protocol"], entry["base_url"])
        print(f"{name} uses {fresh['protocol']} at {fresh['base_url']}")
        optional = name not in config.BUILTINS and fresh["protocol"] != "anthropic"
        key = getpass.getpass("API key (blank for none): " if optional else "API key: ").strip()
        if key:
            if not key.isascii() or not key.isprintable():
                raise ValueError("Invalid API key")
            fresh.update(api_key=key, key_url=fresh["base_url"])
        elif optional:
            fresh["auth"] = "none"
        else:
            raise ValueError("API key required")
    with config.edit() as entries:
        if entries.get(name) != previous:
            raise ValueError("Connection changed while signing in. Please try again.")
        entries[name] = fresh
    if not os.getenv("AKERN_TUI_LOGIN"):
        print(f"Saved. Use AKERN_MODEL={name}/MODEL")


def claude_status():
    from .claude.claude import DROPPED

    try:
        result = subprocess.run(
            ["claude", "auth", "status", "--json"],
            env={k: v for k, v in os.environ.items() if k not in DROPPED},
            capture_output=True,
            timeout=5,
            check=False,
        )
        match json.loads(result.stdout):
            case {"loggedIn": True}:
                return "signed in"
            case {"loggedIn": False}:
                return "not signed in"
    except FileNotFoundError:
        return "CLI not installed"
    except (OSError, ValueError, subprocess.TimeoutExpired):
        pass
    return "could not check login"


def status(name):
    saved = config.read()
    rows = [("CONNECTION", "AUTH", "STATUS")]
    endpoints = {}
    claude = None
    names = (
        [name] if name else list(config.BUILTINS) + sorted(saved.keys() - config.BUILTINS.keys())
    )
    for key in names:
        if key == "claude":
            claude = claude_status()
            rows.append((key, "Claude CLI", claude))
            continue
        if key in saved:
            entry = config.connection(key)
            state = "configured" if entry.get("auth") == "none" else "credentials saved"
        elif key in config.BUILTINS:
            entry = config.BUILTINS[key]
            state = "not configured"
        else:
            raise ValueError(f"Unknown connection. Run akern-proxy login {key}")
        method = {"oauth": "ChatGPT OAuth", "none": "none"}.get(entry.get("auth"), "API key")
        rows.append((key, method, state))
        if name or key in saved:
            endpoints[key] = entry["base_url"]
    widths = [max(map(len, column)) for column in zip(*rows, strict=True)]
    for row in rows:
        print(
            "  ".join(value.ljust(width) for value, width in zip(row, widths, strict=True)).rstrip()
        )
    print()
    for key, url in endpoints.items():
        print(f"{key} → {url}")
    if name:
        state = rows[-1][2]
        if state == "CLI not installed":
            print("Install Claude Code to use this connection.")
            return 1
        if state not in ("signed in", "configured", "credentials saved"):
            print(f"Sign in with  akern-proxy login {name}")
            return 1
        print(f"Run  AKERN_MODEL={name}/MODEL akern")
        return
    if not saved:
        print("No connections saved in akern-proxy. Claude uses its own login.")
    print("Run akern-proxy login to choose a connection or add a new one.")
    if claude == "signed in":
        print("Use Claude now with  AKERN_MODEL=claude/opus akern")
    elif saved:
        print(f"Choose a model with  AKERN_MODEL={next(iter(saved))}/MODEL akern")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    sign_in = commands.add_parser("login", help="add a connection or renew credentials")
    sign_in.add_argument("name", nargs="?")
    sign_in.add_argument("--no-browser", action="store_true", help="print the device URL only")
    commands.add_parser("logout", help="remove a saved connection").add_argument("name")
    commands.add_parser("status", help="show connection and login status").add_argument(
        "name", nargs="?"
    )
    commands.add_parser("serve").add_argument("--port", type=int, default=8377)
    args = parser.parse_args()
    try:
        if args.command == "serve":
            from .server import serve

            return serve(args.port)
        if args.command == "login":
            return login(args)
        if args.command == "status":
            return status(args.name)
        if args.name == "claude":
            return subprocess.run(["claude", "auth", args.command], check=False).returncode
        if args.command == "logout":
            with config.edit() as entries:
                if not entries.pop(args.name, None):
                    raise ValueError("Unknown connection")
            print(f"Removed {args.name}")
            return
    except (ValueError, KeyError, EOFError, OSError, httpx.HTTPError) as e:
        print(f"akern-proxy: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
