"""ChatGPT device authorization. Only the login command prompts a person."""

import base64
import json
import os
import sys
import time
import webbrowser

import httpx

from . import config
from .bridge import ProviderError

AUTH = "https://auth.openai.com"
DEVICE = AUTH + "/api/accounts/deviceauth"
DEVICE_PAGE = AUTH + "/codex/device"
CLIENT_ID = "app_EMoamEEZ73f0CkXaXp7hrann"


def tokens(data, previous=None):
    previous = previous or {}
    access = data["access_token"]
    account = None
    # Read account metadata from the issuer's response. The backend validates the token.
    for token in (data.get("id_token"), access):
        if token and token.count(".") == 2:
            claims = json.loads(base64.urlsafe_b64decode(token.split(".")[1] + "==="))
            account = claims.get("https://api.openai.com/auth", {}).get("chatgpt_account_id")
            if account:
                break
    result = {
        "access_token": access,
        "refresh_token": data.get("refresh_token") or previous.get("refresh_token"),
        "account_id": account or previous.get("account_id"),
    }
    if not all(result.values()):
        raise ValueError("Incomplete ChatGPT credentials. Please log in again.")
    if data.get("expires_in"):
        result["expires_at"] = int(time.time()) + int(data["expires_in"])
    return result


def show_device_login(code, *, browser=True):
    url = DEVICE_PAGE
    tty = sys.stdout.isatty()
    link = url
    if tty and os.environ.get("TERM") != "dumb" and "NO_COLOR" not in os.environ:
        link = f"\033]8;;{url}\033\\{url}\033]8;;\033\\"
    print(f"Open this page to sign in:\n{link}\nEnter {code}. Keep this code private.", flush=True)
    if (
        not browser
        or not tty
        or os.getenv("AKERN_NO_BROWSER")
        or any(os.getenv(k) for k in ("SSH_CLIENT", "SSH_CONNECTION", "SSH_TTY", "CI"))
    ):
        return
    if sys.platform not in ("darwin", "win32") and not (
        os.getenv("DISPLAY") or os.getenv("WAYLAND_DISPLAY")
    ):
        return
    try:
        webbrowser.open(url, new=2)
    except OSError, webbrowser.Error:
        pass  # The plain URL is always available.


def login(*, browser=True):
    return device_login(lambda url, code: show_device_login(code, browser=browser))


def device_login(show, pause=None):
    """Show a page and a code, and wait until someone has entered it. Returns the tokens."""
    with httpx.Client(timeout=30) as client:
        code = (
            client.post(DEVICE + "/usercode", json={"client_id": CLIENT_ID})
            .raise_for_status()
            .json()
        )
        user_code = code.get("user_code") or code["usercode"]
        show(DEVICE_PAGE, user_code)
        deadline = time.monotonic() + min(int(code.get("expires_in") or 900), 900)
        while time.monotonic() < deadline:
            (pause or time.sleep)(max(1, int(code.get("interval") or 5)))
            reply = client.post(
                DEVICE + "/token",
                json={"device_auth_id": code["device_auth_id"], "user_code": user_code},
            )
            if reply.status_code in (403, 404):
                continue
            grant = reply.raise_for_status().json()
            reply = client.post(
                AUTH + "/oauth/token",
                data={
                    "grant_type": "authorization_code",
                    "client_id": CLIENT_ID,
                    "redirect_uri": AUTH + "/deviceauth/callback",
                    "code": grant["authorization_code"],
                    "code_verifier": grant["code_verifier"],
                },
            )
            return tokens(reply.raise_for_status().json())
    raise ValueError("Device code expired. Please log in again.")


def refresh(name, old):
    # The refresh token is single-use. Re-read it under the lock in case another
    # process has already rotated it. A concurrent logout must never be undone.
    with config.edit() as entries:
        entry = entries.get(name, {})
        saved = entry.get("oauth")
        if not saved or entry.get("base_url") != config.CHATGPT or entry.get("auth") != "oauth":
            raise ProviderError(f"Run akern-proxy login {name}", status=401)
        if saved["account_id"] != old["account_id"]:
            raise ProviderError("ChatGPT account changed during request", status=401)
        if saved == old:
            response = httpx.post(
                AUTH + "/oauth/token",
                json={
                    "client_id": CLIENT_ID,
                    "grant_type": "refresh_token",
                    "refresh_token": saved["refresh_token"],
                },
                timeout=30,
            )
            if not response.is_success:
                raise ProviderError(f"Refresh failed. Run akern-proxy login {name}", status=401)
            entry["oauth"] = tokens(response.json(), saved)
        return entry["oauth"]
