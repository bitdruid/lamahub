"""OpenAI/Anthropic-compatible gateway (/v1) in front of both local engines.

Coding harnesses and apps point their base URL at ``<lamahub>/v1`` (OpenAI) or
``<lamahub>`` (Anthropic, which appends /v1/messages). Every POST is routed by
its ``model`` field to the engine that model runs on: llama.cpp starts the
model's llama-server on demand (at its pin's context); ollama gets the model
linked in on first use and the body's model swapped for its ollama name. The
response is relayed byte for byte, streaming included, so whatever the engine
speaks (chat/completions, completions, embeddings, responses, messages) passes
through unchanged.

Auth is its own: clients cannot do the browser login, so the login lets /v1
through (``public_paths`` in shell.py; mounted in app.py) and the gateway checks
the key from the settings (Engine tab) as ``Authorization: Bearer <key>`` or
``x-api-key: <key>``. Without a key the gateway is open, like a plain ollama
or llama-server.
"""

import hmac
import json
from contextlib import nullcontext, suppress
from datetime import datetime
from typing import Any

import httpx
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, StreamingResponse

from lamahub.extensions import logger
from lamahub.services import engines, model_store, settings
from lamahub.services.llamacpp import llamacpp_service
from lamahub.services.models import ModelNotFound, hub

gateway = FastAPI(title="Lamahub API", docs_url=None, redoc_url=None, openapi_url=None)


def _error(status: int, message: str, kind: str) -> JSONResponse:
    return JSONResponse({"error": {"message": message, "type": kind, "code": status}}, status_code=status)


def _authorized(request: Request) -> bool:
    key = settings.get()["api_key"]
    if not key:
        return True
    auth = request.headers.get("authorization", "")
    token = auth[7:].strip() if auth.lower().startswith("bearer ") else request.headers.get("x-api-key", "")
    return hmac.compare_digest(token.encode(), key.encode())


@gateway.middleware("http")
async def require_key(request: Request, call_next):
    if not _authorized(request):
        return _error(401, "invalid or missing api key", "authentication_error")
    return await call_next(request)


@gateway.get("/models")
async def list_models():
    running = {m["name"] for m in (await hub.running())["models"]}
    return {
        "object": "list",
        "data": [
            {
                "id": model["name"],
                "object": "model",
                "created": int(datetime.fromisoformat(model["modified_at"]).timestamp()),
                "owned_by": model["engine"],
                "status": {"value": "loaded" if model["name"] in running else "unloaded"},
            }
            for model in (await hub.list_models())["models"]
        ],
    }


async def _target(name: str, body: dict[str, Any]) -> tuple[str, dict[str, Any], Any]:
    """(upstream base url, body to send, busy-marker context) for the model's engine."""
    model = hub.resolve(name)
    if model_store.get(model.name)["engine"] == engines.OLLAMA:
        url, ollama = await hub.ollama_target(model.name)
        return url, {**body, "model": ollama}, nullcontext()
    proc = await llamacpp_service.ensure_running(model.name)
    return proc.url, body, llamacpp_service.use(proc)


async def _loaded(name: str) -> bool:
    running = {m["name"]: m.get("status") for m in (await hub.running())["models"]}
    with suppress(ModelNotFound):
        name = hub.resolve(name).name
    return running.get(name) not in (None, "failed")


@gateway.post("/{path:path}")
async def relay(path: str, request: Request):
    try:
        body = json.loads(await request.body())
        name = body.get("model")
    except ValueError, AttributeError:
        return _error(400, "request body must be a JSON object", "invalid_request_error")
    if not name:
        return _error(400, "'model' is required", "invalid_request_error")
    if not settings.get()["load_on_request"] and not await _loaded(name):
        return _error(503, f"model '{name}' is not loaded (load on request is off in lamahub)", "api_error")
    try:
        url, body, busy = await _target(name, body)
    except ModelNotFound:
        return _error(404, f"model '{name}' not found", "not_found_error")
    except Exception as e:
        logger.error(f"Gateway could not start {name}: {e}")
        return _error(503, str(e), "api_error")

    client = httpx.AsyncClient(timeout=httpx.Timeout(None, connect=10.0))
    upstream = await client.send(client.build_request("POST", f"{url}/v1/{path}", json=body), stream=True)

    async def relay_body():
        async with busy:
            try:
                async for chunk in upstream.aiter_raw():
                    yield chunk
            finally:
                await upstream.aclose()
                await client.aclose()

    return StreamingResponse(
        relay_body(), status_code=upstream.status_code, media_type=upstream.headers.get("content-type")
    )
