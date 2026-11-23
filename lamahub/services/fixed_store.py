"""Persistent, UI-managed layer of pinned (fixed) models.

Stores user pins in instance/fixed_models.json as
{name: {"num_ctx": int|None, "kind": "chat"|"embed"|None}}. kind selects the
endpoint the residency keeper warm-loads through; None means detect it from the
model's capabilities. Entries written before kind existed read back as None.
Layers on top of the env FIXED_MODELS baseline: env pins are protected and
cannot be edited here, user pins live only in this file and survive restarts.

Also persists the pre-pin context baseline in instance/ctx_baseline.json so a
pin's baked num_ctx can be reverted offline (no registry pull) when unpinned.
See ctx_pin logic in OllamaService.
"""

import os
import threading
from typing import Any

from lamahub.config import INSTANCE_PATH
from lamahub.env import env
from lamahub.extensions import logger
from lamahub.services.jsonfile import read_json, write_json

_STORE_FILE = os.path.join(INSTANCE_PATH, "fixed_models.json")
_BASELINE_FILE = os.path.join(INSTANCE_PATH, "ctx_baseline.json")
_lock = threading.Lock()


def normalize_model_name(model_name: str) -> str:
    """Append the implicit :latest tag ollama uses when none is given."""
    model_name = model_name.strip()
    if model_name and ":" not in model_name:
        return f"{model_name}:latest"
    return model_name


def _read(path: str, label: str) -> dict[str, dict]:
    return read_json(path, label) or {}


def load_pins() -> dict[str, dict]:
    """Return the user pin map {name: {"num_ctx": int|None, "kind": str|None}}."""
    with _lock:
        return _read(_STORE_FILE, "fixed-model store")


def set_pin(model_name: str, num_ctx: int | None, kind: str | None = None) -> None:
    """Add or update a user pin."""
    with _lock:
        pins = _read(_STORE_FILE, "fixed-model store")
        pins[model_name] = {"num_ctx": num_ctx, "kind": kind}
        write_json(_STORE_FILE, pins)
    logger.info(f"Fixed-model store: pinned {model_name} (num_ctx={num_ctx}, kind={kind})")


def remove_pin(model_name: str) -> bool:
    """Remove a user pin. Returns True if it existed."""
    # keys are compared normalized: local-engine pins are stored without :latest
    normalized_name = normalize_model_name(model_name)
    with _lock:
        pins = _read(_STORE_FILE, "fixed-model store")
        keys = [key for key in pins if normalize_model_name(key) == normalized_name]
        if not keys:
            return False
        for key in keys:
            del pins[key]
        write_json(_STORE_FILE, pins)
    logger.info(f"Fixed-model store: unpinned {model_name}")
    return True


# ---------------------------------------------------------------------------
# Context baseline: the model's pre-pin context state, captured once before the
# first bake so unpinning can revert the baked num_ctx offline.
# Entry shape: {name: {"num_ctx": int|None, "default_ctx": int|None}}
#   num_ctx      - explicit Modelfile num_ctx the model had before we touched it
#                  (None if it had none; then default_ctx is the fallback).
#   default_ctx  - probed effective load context when num_ctx was None, i.e. what
#                  a no-options request loaded at (min of server env and model max).


def get_baseline(model_name: str) -> dict | None:
    """Return the stored context baseline for a model, or None if unrecorded."""
    with _lock:
        return _read(_BASELINE_FILE, "ctx baseline store").get(model_name)


def set_baseline(model_name: str, num_ctx: int | None, default_ctx: int | None) -> None:
    """Record a model's pre-pin context baseline (only if not already recorded)."""
    with _lock:
        baselines = _read(_BASELINE_FILE, "ctx baseline store")
        baselines[model_name] = {"num_ctx": num_ctx, "default_ctx": default_ctx}
        write_json(_BASELINE_FILE, baselines)
    logger.info(f"Captured ctx baseline for {model_name}: num_ctx={num_ctx}, default_ctx={default_ctx}")


def remove_baseline(model_name: str) -> None:
    """Forget a model's context baseline (after it has been reverted)."""
    with _lock:
        baselines = _read(_BASELINE_FILE, "ctx baseline store")
        if model_name in baselines:
            del baselines[model_name]
            write_json(_BASELINE_FILE, baselines)


def baseline_names() -> list[str]:
    """Names of every model with a recorded context baseline (i.e. baked by us)."""
    with _lock:
        return list(_read(_BASELINE_FILE, "ctx baseline store").keys())


# ---------------------------------------------------------------------------
# Effective pins: env FIXED_MODELS baseline merged with the UI layer. Shared by
# every backend; the default endpoint's backend keeps these resident.


def _env_fixed_names() -> set[str]:
    return {normalize_model_name(name) for name in env.fixed_models}


def is_env_fixed_model(model_name: str) -> bool:
    """True if the model is pinned via FIXED_MODELS (protected, UI-read-only)."""
    return normalize_model_name(model_name) in _env_fixed_names()


def effective_fixed_models() -> list[dict[str, Any]]:
    """Merge the env baseline and the UI pins into one list.

    Each entry is {name, num_ctx, kind, source}. env entries win on a name
    collision so an env pin can never be shadowed or removed from the UI.
    """
    env_names = _env_fixed_names()
    merged = [
        {"name": name, "num_ctx": env.fixed_model_ctx.get(name), "kind": None, "source": "env"}
        for name in env.fixed_models
    ]
    for name, meta in load_pins().items():
        if normalize_model_name(name) in env_names:
            continue
        meta = meta or {}
        merged.append({"name": name, "num_ctx": meta.get("num_ctx"), "kind": meta.get("kind"), "source": "user"})
    return merged


def effective_fixed_ctx() -> dict[str, int]:
    """name -> num_ctx for every pin (env or UI) that set a context length."""
    return {entry["name"]: entry["num_ctx"] for entry in effective_fixed_models() if entry["num_ctx"]}


def effective_fixed_kinds() -> dict[str, str | None]:
    """name -> stored load kind for every pin; None means detect it."""
    return {entry["name"]: entry.get("kind") for entry in effective_fixed_models()}


def fixed_entry(model_name: str) -> dict[str, Any] | None:
    """The effective pin for a model (env or UI), or None."""
    normalized_name = normalize_model_name(model_name)
    return next((e for e in effective_fixed_models() if normalize_model_name(e["name"]) == normalized_name), None)


def is_fixed_model(model_name: str) -> bool:
    """True if the model is pinned via env or the UI (protected from deletion)."""
    return fixed_entry(model_name) is not None
