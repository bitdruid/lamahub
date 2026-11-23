"""Runtime settings edited in the UI (Engine tab), kept in instance/settings.json.

Everything an admin tunes while the app runs lives here instead of in env
variables, so a change needs no container restart:

    default_args  llama-server args for every local model, one "--flag value" per entry
    idle_timeout  minutes until an idle, unpinned local model stops (0 = never)
    max_models    running local models cap, least recently used evicted (0 = unlimited)
    api_key       bearer key the /v1 gateway demands ("" = open)
    load_on_request  /v1 starts a model that is not loaded (off: only Load/Pin/chat do)
"""

import os
import re
import secrets
import shlex
import threading
from typing import Any

from lamahub.config import INSTANCE_PATH
from lamahub.services.jsonfile import read_json, write_json

_FILE = os.path.join(INSTANCE_PATH, "settings.json")
_DEFAULTS: dict[str, Any] = {
    "default_args": [],
    "idle_timeout": 0,
    "max_models": 0,
    "api_key": "",
    "load_on_request": True,
}
_lock = threading.Lock()


def get() -> dict[str, Any]:
    """All settings, defaults filled in."""
    with _lock:
        return {**_DEFAULTS, **(read_json(_FILE, "settings") or {})}


def check_arg_lines(lines: list[str]) -> list[str]:
    """Normalize pasted llama-server args to one "--flag value..." entry per flag.

    Accepts a pasted command line: several flags per line, shell quoting and
    backslash line continuations. A token starting with "-" opens a new flag
    unless it is a number (-ngl -1). Raises ValueError for unbalanced quotes or
    text before the first flag.
    """
    text = re.sub(r"\\\s*\n", " ", "\n".join(lines))
    try:
        tokens = shlex.split(text)
    except ValueError as e:
        raise ValueError(f"cannot parse the args: {e}") from e
    entries: list[list[str]] = []
    for token in tokens:
        if token.startswith("-") and not re.fullmatch(r"-\d+(\.\d+)?", token):
            entries.append([token])
        elif entries:
            entries[-1].append(token)
        else:
            raise ValueError(f"'{token}' comes before the first flag")
    return [shlex.join(entry) for entry in entries]


def update(data: dict[str, Any]) -> dict[str, Any]:
    """Validate and store the given keys (others untouched); returns all settings."""
    changes: dict[str, Any] = {}
    if "default_args" in data:
        changes["default_args"] = check_arg_lines(list(data["default_args"] or []))
    if "load_on_request" in data:
        changes["load_on_request"] = bool(data["load_on_request"])
    for key in ("idle_timeout", "max_models"):
        if key in data:
            value = int(data[key] or 0)
            if value < 0:
                raise ValueError(f"{key} must not be negative")
            changes[key] = value
    with _lock:
        merged = {**_DEFAULTS, **(read_json(_FILE, "settings") or {}), **changes}
        write_json(_FILE, merged)
    return merged


def new_api_key() -> str:
    """Generate, store and return a fresh /v1 key (the old one stops working)."""
    key = f"lh-{secrets.token_urlsafe(32)}"
    with _lock:
        write_json(_FILE, {**_DEFAULTS, **(read_json(_FILE, "settings") or {}), "api_key": key})
    return key


def revoke_api_key() -> None:
    """Drop the /v1 key: the gateway is open again."""
    with _lock:
        write_json(_FILE, {**_DEFAULTS, **(read_json(_FILE, "settings") or {}), "api_key": ""})
