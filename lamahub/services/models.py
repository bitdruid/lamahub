"""One model list, two engines: dispatch every model to llama.cpp or ollama.

The gguf files under MODELS_PATH are the models (llamacpp.scan_models); the
per-model record (model_store) says which engine runs each one. Everything the
API routes and the gateway do with a model goes through ``hub`` so neither has
to care which engine is behind it. Answers keep ollama's JSON shapes plus an
``engine`` field.
"""

from __future__ import annotations

import json
import os
import shutil
from datetime import datetime, timezone
from typing import Any

from lamahub.config import MODELS_PATH
from lamahub.extensions import logger
from lamahub.services import engines, failures, fixed_store, model_store
from lamahub.services.llamacpp import ModelNotFound, details, llamacpp_service, scan_models
from lamahub.services.ollama import ollama_service
from lamahub.services.ollama_engine import local_ollama

__all__ = ["ModelNotFound", "hub"]


def _is_ollama(name: str) -> bool:
    return model_store.get(name)["engine"] == engines.OLLAMA


class ModelHub:
    def resolve(self, name: str):
        return llamacpp_service.resolve(name)

    async def list_models(self) -> dict[str, Any]:
        return {
            "models": [
                {
                    "name": model.name,
                    "model": model.name,
                    "size": model.size,
                    "modified_at": datetime.fromtimestamp(model.mtime, timezone.utc).isoformat(),
                    "details": details(model),
                    "engine": model_store.get(model.name)["engine"],
                }
                for model in scan_models().values()
            ]
        }

    async def running(self) -> dict[str, Any]:
        """llama.cpp processes plus what the local ollama has loaded, by lamahub name."""
        models = [{**m, "engine": engines.LLAMACPP} for m in (await llamacpp_service.get_running_models())["models"]]
        if local_ollama.running:
            by_ollama = {model_store.get(n)["ollama"]: n for n in scan_models() if model_store.get(n)["ollama"]}
            for entry in (await ollama_service.get_running_models(local_ollama.url)).get("models", []):
                name = by_ollama.get(entry.get("name"), entry.get("name"))
                models.append({**entry, "name": name, "model": name, "engine": engines.OLLAMA})
        listed = {m["name"] for m in models}
        for name, failure in failures.all_failures().items():
            if name not in listed:
                engine = model_store.get(name)["engine"]
                models.append({"name": name, "model": name, "engine": engine, "status": "failed", **failure})
        return {"models": models}

    async def info(self, name: str) -> dict[str, Any]:
        info = await llamacpp_service.show_model_info(name)
        if "error" not in info:
            info["engine"] = model_store.get(self.resolve(name).name)["engine"]
        return info

    async def ollama_target(self, name: str) -> tuple[str, str]:
        """(base url, ollama name) of a model, linked into ollama on first use."""
        return await local_ollama.ensure_linked(self.resolve(name))

    async def load(self, name: str) -> dict[str, Any]:
        try:
            model = self.resolve(name)
            if _is_ollama(model.name):
                url, ollama = await self.ollama_target(model.name)
                kind = (fixed_store.fixed_entry(model.name) or {}).get("kind")
                result = await ollama_service.load_model(url, ollama, kind)
            else:
                result = await llamacpp_service.load_model(model.name)
            if result.get("status") == "error":
                failures.record(model.name, result.get("message", "load failed"))
            else:
                failures.clear(model.name)
            return result
        except Exception as e:
            logger.error(f"Error loading model {name}: {e}")
            failures.record(name, str(e))
            return {"status": "error", "message": str(e)}

    async def unload(self, name: str) -> dict[str, Any]:
        """Stop a running model; on a failed one this dismisses the failure."""
        dismissed = failures.clear(name)
        if llamacpp_service.running_names() & {name}:
            return await llamacpp_service.unload_model(name)
        ollama = model_store.get(name)["ollama"]
        if ollama and local_ollama.running:
            return await ollama_service.unload_model(local_ollama.url, ollama)
        if dismissed:
            return {"status": "success", "message": f"Dismissed the failure of {name}"}
        return {"status": "error", "message": f"Model {name} is not running"}

    async def chat(self, name: str, messages, options, think, tools):
        if _is_ollama(name):
            try:
                url, ollama = await self.ollama_target(name)
            except Exception as e:
                yield json.dumps({"error": str(e)})
                return
            async for line in ollama_service.chat_stream(url, ollama, messages, options, think, tools):
                yield line
        else:
            async for line in llamacpp_service.chat_stream(name, messages, options, think, tools):
                yield line

    async def set_engine(self, name: str, engine: str) -> dict[str, Any]:
        """Switch a model's engine; it is stopped on the old one."""
        model = self.resolve(name)
        if engine == model_store.get(model.name)["engine"]:
            return model_store.get(model.name)
        await self.unload(model.name)
        record = model_store.set_engine(model.name, engine)
        logger.info(f"{model.name} now runs on {engine}")
        return record

    async def pin(self, name: str, num_ctx: int | None, kind: str | None) -> None:
        """Bring a just-pinned model up at its context (background task; errors logged)."""
        try:
            if _is_ollama(name):
                url, ollama = await self.ollama_target(name)
                if num_ctx:
                    await ollama_service.ensure_baked_ctx(url, ollama, num_ctx, kind)
                await ollama_service.load_model(url, ollama, kind)
            else:
                await llamacpp_service.apply_pin(name, num_ctx, kind)
        except Exception as e:
            logger.error(f"Error starting pinned model {name}: {e}")

    async def unpin(self, name: str) -> None:
        ollama = model_store.get(name)["ollama"]
        if _is_ollama(name) and ollama and local_ollama.running:
            await ollama_service.restore_ctx(local_ollama.url, ollama)

    async def keep_pins(self) -> None:
        """Keeper pass: llama.cpp pins run at their ctx, ollama pins stay baked and loaded."""
        await llamacpp_service.keep_pins()
        pins = [e for e in fixed_store.effective_fixed_models() if _is_ollama(e["name"])]
        if not pins or engines.exe_path(engines.OLLAMA) is None:
            return
        loaded = {m["name"] for m in (await self.running())["models"] if m["engine"] == engines.OLLAMA}
        for entry in pins:
            try:
                model = self.resolve(entry["name"])
            except ModelNotFound:
                continue
            url, ollama = await self.ollama_target(model.name)
            if entry["num_ctx"]:
                await ollama_service.ensure_baked_ctx(url, ollama, entry["num_ctx"], entry.get("kind"))
            if model.name not in loaded:
                logger.info(f"Keeping fixed model resident: loading {model.name} on ollama")
                result = await ollama_service.load_model(url, ollama, entry.get("kind"))
                if result.get("status") == "error":
                    failures.record(model.name, result.get("message", "load failed"))

    async def delete(self, name: str) -> dict[str, Any]:
        try:
            model = self.resolve(name)
        except ModelNotFound as e:
            return {"status": "error", "message": str(e)}
        await llamacpp_service.stop(model.name)
        await local_ollama.unlink(model.name)
        if model.own_dir:
            shutil.rmtree(model.own_dir)
        else:
            for path in model.files:
                os.remove(path)
        model_store.drop(model.name)
        logger.info(f"Deleted model {model.name} from {MODELS_PATH}")
        return {"status": "success", "message": f"Model {model.name} deleted"}

    async def shutdown(self) -> None:
        await llamacpp_service.shutdown()
        await local_ollama.stop()


hub = ModelHub()
