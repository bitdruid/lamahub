"""Per-model records for the gguf models under MODELS_PATH (instance/models.json).

    {name: {"engine": "llama.cpp" | "ollama",
            "args": ["--flag value", ...],   # llama-server args (llama.cpp only)
            "ollama": "<name in ollama>"}}  # set once the model is linked into ollama

A model without a record runs on llama.cpp. The files stay the single source:
ollama only holds links to them (see ollama_engine).
"""

import os
import threading
from typing import Any

from lamahub.config import INSTANCE_PATH
from lamahub.services import settings
from lamahub.services.engines import KINDS, LLAMACPP
from lamahub.services.jsonfile import read_json, write_json

_FILE = os.path.join(INSTANCE_PATH, "models.json")
_lock = threading.Lock()


def get(name: str) -> dict[str, Any]:
    """The model's record with defaults (engine llama.cpp, no args, not linked)."""
    with _lock:
        record = (read_json(_FILE, "model store") or {}).get(name) or {}
    return {"engine": LLAMACPP, "args": [], "ollama": None, **record}


def _update(name: str, **changes: Any) -> dict[str, Any]:
    with _lock:
        store = read_json(_FILE, "model store") or {}
        record = {**store.get(name, {}), **changes}
        store[name] = {k: v for k, v in record.items() if v not in (None, [], "")}
        write_json(_FILE, store)
    return get(name)


def set_engine(name: str, engine: str) -> dict[str, Any]:
    if engine not in KINDS:
        raise ValueError(f"engine must be one of {', '.join(KINDS)}")
    return _update(name, engine=engine)


def set_args(name: str, lines: list[str]) -> dict[str, Any]:
    """Store llama-server args; raises ValueError on a line that is not a flag."""
    return _update(name, args=settings.check_arg_lines(lines))


def set_ollama(name: str, ollama_name: str | None) -> dict[str, Any]:
    return _update(name, ollama=ollama_name)


def drop(name: str) -> None:
    with _lock:
        store = read_json(_FILE, "model store") or {}
        if store.pop(name, None) is not None:
            write_json(_FILE, store)
