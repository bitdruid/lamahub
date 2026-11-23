"""The local ollama engine: one ``ollama serve`` child, fed by links into MODELS_PATH.

Ollama keeps models in its own blob store (instance/ollama). Lamahub never lets
it hold weights there: to run a /models gguf on ollama, the file is hashed once
and *symlinked* into the store as blobs/sha256-<digest>, then /api/create builds
the model from it — no copy. A registry pull goes the other way: after ollama
downloaded it, the weights (and a vision projector) move into
MODELS_PATH/<name>/ and the blob is replaced by a link. Ollama's delete and
startup prune only remove the links, never the files in /models.

Verified against ollama 0.40: create accepts a linked blob, chat runs from it,
restart keeps it, delete removes only the link.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
import re
import shutil
import socket
from collections.abc import AsyncIterator
from contextlib import suppress
from typing import Any

import httpx

from lamahub.config import INSTANCE_PATH, MODELS_PATH
from lamahub.extensions import logger
from lamahub.services import engines, model_store, settings
from lamahub.services.jsonfile import read_json, write_json
from lamahub.services.ollama import ollama_service

_STORE = os.path.join(INSTANCE_PATH, "ollama")
_BLOBS = os.path.join(_STORE, "blobs")
_DIGESTS_FILE = os.path.join(INSTANCE_PATH, "gguf_digests.json")
_START_TIMEOUT = 60.0

_MODEL_LAYER = "application/vnd.ollama.image.model"
_PROJECTOR_LAYER = "application/vnd.ollama.image.projector"


def ollama_name(name: str) -> str:
    """A lamahub model name as an ollama name: lowercase, [a-z0-9._-], one optional :tag."""
    base, _, tag = name.lower().partition(":")
    clean = lambda part: re.sub(r"[^a-z0-9._-]+", "-", part).strip("-._")  # noqa: E731
    return f"{clean(base) or 'model'}:{clean(tag) or 'latest'}"


def _manifest_path(name: str) -> str:
    """Where ollama keeps the manifest of a pulled name (library/<m>, <ns>/<m>, <host>/<ns>/<m>)."""
    base, _, tag = name.partition(":")
    parts = base.split("/")
    if len(parts) == 1:
        parts = ["registry.ollama.ai", "library", *parts]
    elif len(parts) == 2:
        parts = ["registry.ollama.ai", *parts]
    return os.path.join(_STORE, "manifests", *parts, tag or "latest")


def _sha256(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 22), b""):
            digest.update(chunk)
    return digest.hexdigest()


def remember_digest(path: str, digest: str) -> None:
    """Record a sha256 computed elsewhere (a download hashes inline) so linking skips the hash."""
    stat = os.stat(path)
    cache = read_json(_DIGESTS_FILE, "gguf digests") or {}
    cache[path] = {"size": stat.st_size, "mtime": stat.st_mtime, "sha256": digest}
    write_json(_DIGESTS_FILE, cache)


async def _digest(path: str) -> str:
    """sha256 of a gguf, cached by (path, size, mtime): hashing tens of GB takes a while."""
    stat = os.stat(path)
    cache = read_json(_DIGESTS_FILE, "gguf digests") or {}
    entry = cache.get(path)
    if entry and entry.get("size") == stat.st_size and entry.get("mtime") == stat.st_mtime:
        return entry["sha256"]
    logger.info(f"Hashing {os.path.basename(path)} for ollama ({stat.st_size / 1e9:.1f} GB)")
    digest = await asyncio.to_thread(_sha256, path)
    remember_digest(path, digest)
    return digest


def _link_blob(path: str, digest: str) -> None:
    """Point blobs/sha256-<digest> at a /models file (replacing a stale link)."""
    os.makedirs(_BLOBS, exist_ok=True)
    blob = os.path.join(_BLOBS, f"sha256-{digest}")
    if os.path.islink(blob):
        if os.readlink(blob) == path:
            return
        os.remove(blob)
    elif os.path.exists(blob):
        return  # a real blob with the same content serves just as well
    os.symlink(path, blob)


class LocalOllama:
    """Lifecycle of the ``ollama serve`` child plus linking models in and out."""

    def __init__(self) -> None:
        self._process: asyncio.subprocess.Process | None = None
        self._port = 0
        self._lock = asyncio.Lock()

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self._port}"

    @property
    def running(self) -> bool:
        return self._process is not None and self._process.returncode is None

    async def ensure_started(self) -> str:
        """Start ollama serve when needed; returns its base URL."""
        async with self._lock:
            if self.running:
                return self.url
            exe = engines.exe_path(engines.OLLAMA)
            if exe is None:
                raise RuntimeError("no ollama engine installed (Engine tab)")
            with socket.socket() as sock:
                sock.bind(("127.0.0.1", 0))
                self._port = sock.getsockname()[1]
            current = settings.get()
            env = {
                **os.environ,
                "OLLAMA_HOST": f"127.0.0.1:{self._port}",
                "OLLAMA_MODELS": _STORE,
                # the same idle/cap policy as llama.cpp (read at start)
                "OLLAMA_KEEP_ALIVE": f"{current['idle_timeout']}m" if current["idle_timeout"] else "-1",
                "OLLAMA_MAX_LOADED_MODELS": str(current["max_models"] or 0),
            }
            logger.info(f"Starting ollama serve on port {self._port}")
            self._process = await asyncio.create_subprocess_exec(
                exe, "serve", env=env, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.STDOUT,
                start_new_session=True, limit=1 << 20,
            )  # fmt: skip
            asyncio.create_task(self._pump(self._process))
            async with httpx.AsyncClient(timeout=2.0) as client:
                for _ in range(int(_START_TIMEOUT * 4)):
                    if self._process.returncode is not None:
                        raise RuntimeError(f"ollama serve exited with code {self._process.returncode} (see log)")
                    with suppress(httpx.HTTPError):
                        if (await client.get(f"{self.url}/api/version")).status_code == 200:
                            return self.url
                    await asyncio.sleep(0.25)
            raise RuntimeError("ollama serve did not come up")

    @staticmethod
    async def _pump(process: asyncio.subprocess.Process) -> None:
        assert process.stdout is not None
        while raw := await process.stdout.readline():
            logger.debug(f"[ollama] {raw.decode(errors='replace').rstrip()}")
        code = await process.wait()
        if code not in (0, -15):
            logger.error(f"ollama serve exited with code {code}")

    async def stop(self) -> None:
        async with self._lock:
            if not self.running:
                return
            assert self._process is not None
            self._process.terminate()
            try:
                await asyncio.wait_for(self._process.wait(), timeout=15)
            except asyncio.TimeoutError:
                self._process.kill()
                await self._process.wait()
            logger.info("Stopped ollama serve")

    async def _present(self, url: str, name: str) -> bool:
        tags = await ollama_service.list_models(url)
        return any(m.get("name") == name for m in tags.get("models", []))

    async def ensure_linked(self, model: Any) -> tuple[str, str]:
        """The model as an ollama model, linking it in on first use: (base url, ollama name)."""
        url = await self.ensure_started()
        record = model_store.get(model.name)
        files = list(model.files) + ([model.mmproj] if model.mmproj else [])
        mapping = {}
        # (re)link every pass: links hold absolute paths, a moved models folder heals here
        for path in files:
            digest = await _digest(path)
            _link_blob(path, digest)
            mapping[os.path.basename(path)] = f"sha256:{digest}"
        if record["ollama"] and await self._present(url, record["ollama"]):
            return url, record["ollama"]
        name = record["ollama"] or ollama_name(model.name)
        async with httpx.AsyncClient(timeout=httpx.Timeout(60.0, read=900.0)) as client:
            response = await client.post(f"{url}/api/create", json={"model": name, "files": mapping, "stream": False})
        if response.status_code >= 400:
            raise RuntimeError(f"ollama create failed: {response.text[:300]}")
        model_store.set_ollama(model.name, name)
        logger.info(f"Linked {model.name} into ollama as {name}")
        return url, name

    async def unlink(self, name: str) -> None:
        """Drop the model from ollama (only its links go); safe when not linked."""
        ollama = model_store.get(name)["ollama"]
        if ollama and self.running:
            await ollama_service.delete_model(self.url, ollama)
        model_store.set_ollama(name, None)

    async def pull(self, name: str) -> AsyncIterator[str]:
        """Pull from the ollama registry, then move the weights into MODELS_PATH/<name>/.

        Yields ollama's pull progress lines (JSON) and a final status line.
        """
        folder = os.path.join(MODELS_PATH, name)
        if os.path.exists(folder):
            yield json.dumps({"error": f"{name} already exists in the models folder"})
            return
        try:
            url = await self.ensure_started()
            async for line in ollama_service.pull_model_stream(url, name):
                yield line
                if '"error"' in line:
                    return
            yield json.dumps({"status": "moving weights into the models folder"})
            await asyncio.to_thread(self._adopt, name, folder)
            model_store.set_engine(name, engines.OLLAMA)
            model_store.set_ollama(name, name if ":" in name else f"{name}:latest")
            logger.info(f"Pulled {name} via ollama into {folder}")
            yield json.dumps({"status": "success"})
        except Exception as e:
            logger.error(f"Pull of {name} failed: {e}")
            yield json.dumps({"error": str(e)})

    @staticmethod
    def _adopt(name: str, folder: str) -> None:
        """Move a pulled model's weights (+ projector) into folder, leaving links behind."""
        with open(_manifest_path(name), encoding="utf-8") as fh:
            layers = json.load(fh).get("layers") or []
        stem = re.sub(r"[^A-Za-z0-9._-]+", "-", name).strip("-")
        os.makedirs(folder)
        for layer in layers:
            target = {_MODEL_LAYER: f"{stem}.gguf", _PROJECTOR_LAYER: f"mmproj-{stem}.gguf"}.get(layer["mediaType"])
            if not target:
                continue
            blob = os.path.join(_BLOBS, layer["digest"].replace(":", "-"))
            dest = os.path.join(folder, target)
            shutil.move(os.path.realpath(blob), dest)
            if os.path.lexists(blob):
                os.remove(blob)
            os.symlink(dest, blob)


local_ollama = LocalOllama()
