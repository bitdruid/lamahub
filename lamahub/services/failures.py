"""Models that failed to start, kept until they start or the user dismisses them.

Both engines report here (a llama-server exiting during load, an ollama load
error, a pin the keeper cannot bring up); the rail shows each entry as a
red "Failed" badge with the error. In memory only: a restart starts clean.
"""

import time
from typing import Any

_failures: dict[str, dict[str, Any]] = {}


def record(name: str, error: str, retry_at: float | None = None) -> None:
    entry = _failures.setdefault(name, {})
    entry.update(error=error, at=time.time())
    if retry_at is not None:
        entry["retry_at"] = retry_at


def clear(name: str) -> bool:
    return _failures.pop(name, None) is not None


def all_failures() -> dict[str, dict[str, Any]]:
    return dict(_failures)
