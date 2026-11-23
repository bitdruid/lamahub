"""REST API for the UI: models, chat, deploys, engines and settings.

The gguf files under MODELS_PATH are the models; ``hub`` dispatches each one
to the engine its record names (llama.cpp or ollama). Answers keep ollama's
JSON shapes plus an ``engine`` field, so the frontend parses one format.
"""

import asyncio
import os
import re
import shlex
from typing import Any

from fastapi import APIRouter
from fastapi.responses import StreamingResponse

from lamahub.extensions import logger
from lamahub.services import engines, fixed_store, hf_deploy, hf_hub, model_store, settings
from lamahub.services.llamacpp import companion_args, companion_role, llamacpp_service, resolve_args
from lamahub.services.models import ModelNotFound, hub
from lamahub.services.ollama import MODEL_KINDS
from lamahub.services.ollama_engine import local_ollama
from lamahub.services.system import resources

api = APIRouter(prefix="/api")

# a deployed or pulled model's name becomes its folder under MODELS_PATH
_FOLDER_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:-]*$")
_PULL_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:/-]*$")


def _sse(lines) -> StreamingResponse:
    """Relay an async iterator of JSON lines as a server-sent event stream."""

    async def events():
        async for line in lines:
            yield f"data: {line}\n\n"

    return StreamingResponse(events(), media_type="text/event-stream")


def _error(message: str) -> dict[str, str]:
    return {"status": "error", "message": message}


@api.get("/logs")
async def get_logs(limit: int = 500):
    """Return recent application log entries for the Log tab."""
    limit = max(1, min(limit, 5000))
    return {"entries": logger.read_entries(limit)}


# ---------------------------------------------------------------------------
# Models


@api.get("/models")
async def get_models():
    # not logged: the dashboard polls this
    return await hub.list_models()


@api.get("/models/running")
async def get_running_models():
    # not logged: polled every ~5s by the rail
    return await hub.running()


@api.get("/system")
async def get_system():
    """cpu, ram, vram per GPU and the models disk, for the navbar status (polled)."""
    return await asyncio.to_thread(resources.snapshot)


@api.get("/models/fixed")
async def get_fixed_models():
    """Fixed models (env baseline + UI pins): [{name, num_ctx, kind, source}]."""
    return {"models": fixed_store.effective_fixed_models()}


# Declared before the generic "/models/{model_name:path}" routes so a
# "/models/fixed/..." path is not swallowed by them.
@api.put("/models/fixed/{model_name:path}")
async def pin_fixed_model(model_name: str, data: dict[str, Any]):
    """Pin a model: keep it running, optionally at a fixed context length."""
    if fixed_store.is_env_fixed_model(model_name):
        return _error(f"Model {model_name} is set via FIXED_MODELS and cannot be edited")
    try:
        model = hub.resolve(model_name)
    except ModelNotFound as e:
        return _error(str(e))

    num_ctx = data.get("num_ctx")
    if num_ctx is not None:
        try:
            num_ctx = int(num_ctx)
        except TypeError, ValueError:
            return _error("num_ctx must be an integer")
        if num_ctx <= 0:
            return _error("num_ctx must be positive")
    # kind: how the model loads (chat or embedding); null = detect it
    kind = data.get("kind") or None
    if kind is not None and kind not in MODEL_KINDS:
        return _error(f"kind must be one of {', '.join(MODEL_KINDS)}")

    max_ctx = await llamacpp_service.get_model_max_ctx(model.name)
    clamped = bool(num_ctx and max_ctx and num_ctx > max_ctx)
    if clamped:
        num_ctx = max_ctx
    fixed_store.set_pin(model.name, num_ctx, kind)
    logger.info(f"Pinned {model.name} (num_ctx={num_ctx}, kind={kind})")
    # starting can take minutes; the rail shows it loading meanwhile
    asyncio.create_task(hub.pin(model.name, num_ctx, kind))
    if clamped:
        return {"status": "success", "message": f"num_ctx clamped to model maximum {num_ctx}", "num_ctx": num_ctx}
    return {"status": "success"}


@api.delete("/models/fixed/{model_name:path}")
async def unpin_fixed_model(model_name: str):
    """Remove a UI pin; env FIXED_MODELS entries cannot be removed here."""
    if fixed_store.is_env_fixed_model(model_name):
        return _error(f"Model {model_name} is set via FIXED_MODELS and cannot be removed")
    if not fixed_store.remove_pin(model_name):
        return _error(f"Model {model_name} is not pinned")
    await hub.unpin(model_name)
    logger.info(f"Unpinned {model_name}")
    return {"status": "success"}


@api.post("/models/pull")
async def pull_model(data: dict[str, Any]):
    """Pull from the ollama registry (local ollama engine); lands in the models folder."""
    name = (data.get("name") or "").strip()
    if not _PULL_NAME.match(name) or ".." in name:
        return _error("A model name like qwen3:8b is required")
    logger.info(f"Pulling {name} via ollama")
    return _sse(local_ollama.pull(name))


@api.delete("/models/{model_name:path}")
async def delete_model(model_name: str):
    if fixed_store.is_fixed_model(model_name):
        if fixed_store.is_env_fixed_model(model_name):
            return _error(f"Model {model_name} is configured in FIXED_MODELS")
        return _error(f"Model {model_name} is pinned; unpin it before deleting")
    logger.info(f"Deleting model: {model_name}")
    return await hub.delete(model_name)


@api.post("/models/{model_name:path}/unload")
async def unload_model(model_name: str):
    logger.info(f"Unloading model: {model_name}")
    return await hub.unload(model_name)


@api.post("/models/{model_name:path}/load")
async def load_model(model_name: str):
    logger.info(f"Loading model: {model_name}")
    return await hub.load(model_name)


@api.put("/models/{model_name:path}/engine")
async def set_model_engine(model_name: str, data: dict[str, Any]):
    """Run the model on llama.cpp or ollama ({"engine": ...}); it stops on the old one."""
    try:
        record = await hub.set_engine(model_name, data.get("engine") or "")
    except (ModelNotFound, ValueError) as e:
        return _error(str(e))
    return {"status": "success", "engine": record["engine"]}


def _as_pair(line: str) -> list[str]:
    """'--flag value' -> ['--flag', 'value']: a pair's value is one argument, shown unquoted."""
    tokens = shlex.split(line)
    return [tokens[0], " ".join(tokens[1:])]


@api.get("/models/{model_name:path}/args")
async def get_model_args(model_name: str):
    """A model's own llama-server args as [flag, value] pairs, plus what they can reference."""
    try:
        model = hub.resolve(model_name)
    except ModelNotFound as e:
        return _error(str(e))
    applied = resolve_args(settings.get()["default_args"] + model_store.get(model.name)["args"], model.folder)
    derived = companion_args(model, applied)
    return {
        "pairs": [_as_pair(line) for line in model_store.get(model.name)["args"]],
        "folder": model.folder,
        "files": [
            {"name": os.path.basename(p), "role": " ".join(filter(None, companion_role(p) or ("other",)))}
            for p in model.companions
        ],
        "defaults": [_as_pair(line) for line in settings.get()["default_args"]],
        # what lamahub adds from the files with the args as saved, and what it left to the user
        "derived": [_as_pair(line) for line in settings.check_arg_lines([shlex.join(derived["args"])])],
        "notes": derived["notes"],
    }


@api.put("/models/{model_name:path}/args")
async def put_model_args(model_name: str, data: dict[str, Any]):
    """Store a model's llama-server args: {"pairs": [[flag, value], ...], "paste": "<command line>"}.

    The pasted text is appended after the pairs; both are normalized to one flag per
    entry. A running model restarts with them.
    """
    # a pair's value is exactly one argument (spaces and quotes included)
    pairs = [(flag.strip(), value) for flag, value in data.get("pairs") or [] if flag.strip()]
    lines = [shlex.join([flag, value]) if value != "" else flag for flag, value in pairs]
    lines += [data.get("paste") or ""]
    try:
        model = hub.resolve(model_name)
        record = model_store.set_args(model.name, lines)
    except (ModelNotFound, ValueError) as e:
        return _error(str(e))
    logger.info(f"Start args for {model.name}: {record['args'] or 'none'}")
    restarting = model.name in llamacpp_service.running_names()
    if restarting:
        asyncio.create_task(llamacpp_service.restart_if_running(model.name))
    return {"status": "success", "restarting": restarting}


@api.get("/models/{model_name:path}/info")
async def get_model_info(model_name: str):
    return await hub.info(model_name)


@api.post("/chat")
async def chat(data: dict[str, Any]):
    """Chat with a model (streamed as ollama /api/chat lines)."""
    model_name = data.get("model")
    messages = data.get("messages", [])
    if not model_name:
        return {"error": "Model name is required"}
    if not messages:
        return {"error": "Messages are required"}
    options, think, tools = data.get("options"), data.get("think", False), data.get("tools")
    logger.info(f"Chat with model: {model_name}, options: {options}, think: {think}, tools: {bool(tools)}")
    return _sse(hub.chat(model_name, messages, options, think, tools))


# ---------------------------------------------------------------------------
# HF deploy (services/hf_deploy.py)


@api.get("/hf/search")
async def hf_search(q: str = "", cursor: str = ""):
    """Search GGUF repos on HuggingFace (cursor-paginated)."""
    return await hf_hub.search_models(q, cursor)


@api.get("/hf/repo/{repo:path}/quants")
async def hf_repo_quants(repo: str):
    """A repo's variants: quants of the model, then companions (mmproj, mtp, ...)."""
    return {"quants": await hf_hub.repo_quants(repo)}


@api.post("/hf/deploy")
async def hf_deploy_model(data: dict[str, Any]):
    """Queue a deploy into the models folder; it runs detached (watch /hf/deploy/status).

    For a companion variant, model_name is the existing model it joins.
    """
    repo = data.get("repo")
    family = data.get("family")
    model_name = (data.get("model_name") or "").strip()
    if not repo or not family or not model_name:
        return _error("repo, family and model_name are required")
    if not _FOLDER_NAME.match(model_name):
        return _error("Model name: letters, digits, . _ : - only (it becomes a folder)")
    result = hf_deploy.deploys.enqueue(repo, family, model_name)
    if result["status"] == "queued":
        logger.info(f"Queued HF {repo} [{family}] as {model_name} (#{result['position']})")
    return {**result, "model_name": model_name}


@api.delete("/hf/deploy/queue/{job_id}")
async def hf_cancel_queued(job_id: int):
    if hf_deploy.deploys.cancel(job_id):
        return {"status": "success"}
    return _error("Not queued (already running or finished)")


@api.get("/hf/deploy/status")
async def hf_deploy_status():
    """Live deploy, waiting queue and recent results, for the client poll."""
    return hf_deploy.deploys.status()


# ---------------------------------------------------------------------------
# Engines (services/engines.py)


@api.get("/engines")
async def get_engines():
    """Installed engines (both kinds), the active ones and the running install."""
    return {
        "installed": engines.installed(),
        "active": {kind: engines.active_id(kind) for kind in engines.KINDS},
        "install": engines.installer.status,
    }


@api.get("/engines/{kind}/releases")
async def get_engine_releases(kind: str):
    if kind not in engines.KINDS:
        return {"releases": [], "error": f"unknown engine {kind}"}
    try:
        return {"releases": await engines.releases(kind)}
    except Exception as e:
        logger.error(f"Listing {kind} releases failed: {e}")
        return {"releases": [], "error": str(e)}


@api.post("/engines/{kind}/install")
async def install_engine(kind: str, data: dict[str, Any]):
    build, variant = data.get("build"), data.get("variant")
    if not build or not variant:
        return _error("build and variant are required")
    logger.info(f"Installing {kind} engine {build}-{variant}")
    return engines.installer.start(kind, build, variant)


@api.post("/engines/{kind}/{engine_id}/activate")
async def activate_engine(kind: str, engine_id: str):
    if not engines.activate(kind, engine_id):
        return _error(f"{kind} engine {engine_id} is not installed")
    if kind == engines.OLLAMA:
        # the running serve is the old build; the next use starts the new one
        await local_ollama.stop()
    return {"status": "success"}


@api.delete("/engines/{kind}/{engine_id}")
async def delete_engine(kind: str, engine_id: str):
    if engines.remove(kind, engine_id):
        return {"status": "success"}
    return _error("Not installed, or the active engine")


# ---------------------------------------------------------------------------
# Runtime settings (services/settings.py)


@api.get("/settings")
async def get_settings():
    return settings.get()


@api.put("/settings")
async def put_settings(data: dict[str, Any]):
    """Store default_args / idle_timeout / max_models (the api key has its own routes)."""
    before = settings.get()
    try:
        editable = ("default_args", "idle_timeout", "max_models", "load_on_request")
        values = settings.update({k: v for k, v in data.items() if k in editable})
    except (TypeError, ValueError) as e:
        return _error(str(e))
    logger.info(
        f"Settings: default_args={values['default_args'] or 'none'}, "
        f"idle_timeout={values['idle_timeout']}, max_models={values['max_models']}, "
        f"load_on_request={values['load_on_request']}"
    )
    # ollama reads idle/cap at start: restart it (lazily, on next use) when they changed
    if (before["idle_timeout"], before["max_models"]) != (values["idle_timeout"], values["max_models"]):
        await local_ollama.stop()
    return {"status": "success", **values}


@api.post("/settings/api-key")
async def generate_api_key():
    """A fresh /v1 key; the previous one stops working."""
    logger.info("Generated a new /v1 API key")
    return {"status": "success", "api_key": settings.new_api_key()}


@api.delete("/settings/api-key")
async def revoke_api_key():
    settings.revoke_api_key()
    logger.warning("Revoked the /v1 API key: the gateway is open")
    return {"status": "success"}
