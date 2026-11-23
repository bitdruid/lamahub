"""Prebuilt engines (llama.cpp, ollama), downloaded from their GitHub releases.

llama.cpp publishes ready Linux binaries per build, CUDA included (the cuda
runtime ships as a separate ``cudart-*`` tarball unpacked into the same folder;
the binaries resolve libraries from their own directory). Ollama ships one
``ollama-linux-amd64.tar.zst`` bundle with its CUDA libraries. The driver
(libcuda) comes from the host via the NVIDIA container toolkit.

Layout: <ENGINES_PATH>/<kind>/<build>-<variant>/ with an engine.json meta; the
active build per kind is recorded in <ENGINES_PATH>/engines.json. One install
runs at a time and reports through ``installer.status``.
"""

from __future__ import annotations

import asyncio
import os
import re
import shutil
import tarfile
import time
from typing import Any

import httpx

from lamahub.config import ENGINES_PATH
from lamahub.extensions import logger
from lamahub.services.jsonfile import read_json, write_json

LLAMACPP = "llama.cpp"
OLLAMA = "ollama"
KINDS = (LLAMACPP, OLLAMA)

_REPOS = {LLAMACPP: "ggml-org/llama.cpp", OLLAMA: "ollama/ollama"}
_EXE = {LLAMACPP: "llama-server", OLLAMA: os.path.join("bin", "ollama")}
_VERSION_ARGS = {LLAMACPP: ["--version"], OLLAMA: ["-v"]}

# llama-b12633-bin-ubuntu-cuda-13.5-x64.tar.gz / llama-b12633-bin-ubuntu-x64.tar.gz (cpu)
_LLAMA_BIN_RE = re.compile(r"^llama-(?P<build>b\d+)-bin-ubuntu-(?:(?P<variant>cuda-[\d.]+)-)?x64\.tar\.gz$")
_LLAMA_CUDART_RE = re.compile(r"^cudart-llama-(?:b\d+-)?bin-ubuntu-(?P<variant>cuda-[\d.]+)-x64\.tar\.gz$")
# the default bundle carries cpu + cuda runners
_OLLAMA_ASSET = "ollama-linux-amd64.tar.zst"

_TIMEOUT = httpx.Timeout(60.0, connect=20.0)
_RELEASES_TTL = 600.0
_STATE_FILE = os.path.join(ENGINES_PATH, "engines.json")
_META = "engine.json"

_releases_cache: dict[str, tuple[float, list[dict]]] = {}


def _asset(asset: dict) -> dict:
    return {"name": asset["name"], "url": asset["browser_download_url"], "size": asset.get("size") or 0}


def _variants(kind: str, release: dict) -> list[dict]:
    """Installable variants of one release: [{variant, assets: [{name, url, size}], size}]."""
    assets = release.get("assets") or []
    variants = []
    if kind == OLLAMA:
        bundle = next((a for a in assets if a["name"] == _OLLAMA_ASSET), None)
        if bundle:
            variants.append({"variant": "linux-amd64", "assets": [_asset(bundle)]})
    else:
        binaries, runtimes = {}, {}
        for asset in assets:
            if match := _LLAMA_BIN_RE.match(asset["name"]):
                binaries[match["variant"] or "cpu"] = _asset(asset)
            elif match := _LLAMA_CUDART_RE.match(asset["name"]):
                runtimes[match["variant"]] = _asset(asset)
        for variant, binary in binaries.items():
            # a cuda build without its runtime tarball would not start
            if variant.startswith("cuda") and variant not in runtimes:
                continue
            variants.append(
                {"variant": variant, "assets": [binary] + ([runtimes[variant]] if variant in runtimes else [])}
            )
        # newest cuda first, cpu last
        variants.sort(key=lambda v: (v["variant"] == "cpu", [-int(p) for p in re.findall(r"\d+", v["variant"])]))
    for variant in variants:
        variant["size"] = sum(a["size"] for a in variant["assets"])
    return variants


async def releases(kind: str) -> list[dict]:
    """Recent builds with their installable variants (cached, GitHub rate limits)."""
    cached = _releases_cache.get(kind)
    if cached and cached[0] > time.time():
        return cached[1]
    async with httpx.AsyncClient(timeout=_TIMEOUT, follow_redirects=True) as client:
        response = await client.get(f"https://api.github.com/repos/{_REPOS[kind]}/releases", params={"per_page": 10})
        response.raise_for_status()
    result = [
        {"build": r["tag_name"], "published": r.get("published_at"), "variants": variants}
        for r in response.json()
        # llama.cpp flags every build as prerelease; ollama uses the flag for its rcs
        if not (kind == OLLAMA and r.get("prerelease")) and (variants := _variants(kind, r))
    ][:8]
    _releases_cache[kind] = (time.time() + _RELEASES_TTL, result)
    return result


async def _release(kind: str, build: str) -> dict | None:
    """One build with its variants: from the cached list, else fetched by tag (older builds)."""
    cached = next((r for r in await releases(kind) if r["build"] == build), None)
    if cached:
        return cached
    async with httpx.AsyncClient(timeout=_TIMEOUT, follow_redirects=True) as client:
        response = await client.get(f"https://api.github.com/repos/{_REPOS[kind]}/releases/tags/{build}")
    if response.status_code != 200:
        return None
    return {"build": build, "variants": _variants(kind, response.json())}


def _root(kind: str) -> str:
    return os.path.join(ENGINES_PATH, kind)


def _dir_size(path: str) -> int:
    """Bytes on disk, library symlinks not counted twice."""
    paths = (os.path.join(r, f) for r, _d, files in os.walk(path) for f in files)
    return sum(os.path.getsize(p) for p in paths if not os.path.islink(p))


def _installed_exe(kind: str, engine_id: str) -> str | None:
    path = os.path.join(_root(kind), engine_id, _EXE[kind])
    return path if engine_id and os.path.isfile(path) else None


def active_id(kind: str) -> str | None:
    """Id of the kind's active engine, when it is still installed."""
    engine_id = (read_json(_STATE_FILE, "engine state") or {}).get(kind)
    return engine_id if engine_id and _installed_exe(kind, engine_id) else None


def exe_path(kind: str) -> str | None:
    """The active engine's executable (llama-server / ollama), or None."""
    engine_id = active_id(kind)
    return _installed_exe(kind, engine_id) if engine_id else None


def activate(kind: str, engine_id: str) -> bool:
    if kind not in KINDS or not _installed_exe(kind, engine_id):
        return False
    write_json(_STATE_FILE, {**(read_json(_STATE_FILE, "engine state") or {}), kind: engine_id})
    logger.info(f"Active {kind} engine: {engine_id}")
    return True


def installed() -> list[dict]:
    """Installed engines of every kind, newest build first."""
    engines = []
    for kind in KINDS:
        if not os.path.isdir(_root(kind)):
            continue
        active = active_id(kind)
        for engine_id in os.listdir(_root(kind)):
            meta = read_json(os.path.join(_root(kind), engine_id, _META), "engine meta")
            if meta:
                engines.append({**meta, "kind": kind, "id": engine_id, "active": engine_id == active})
    engines.sort(key=lambda e: (e["kind"], -e.get("installed", 0)))
    return engines


def remove(kind: str, engine_id: str) -> bool:
    path = os.path.join(_root(kind), engine_id)
    if kind not in KINDS or engine_id == active_id(kind) or not os.path.isfile(os.path.join(path, _META)):
        return False
    shutil.rmtree(path, ignore_errors=True)
    logger.info(f"Removed {kind} engine {engine_id}")
    return True


async def _version(kind: str, exe: str) -> str:
    """The engine's version line; raises with its output when it does not run."""
    # OLLAMA_HOST points nowhere: `ollama -v` would otherwise report a server already running on the host
    env = {**os.environ, "OLLAMA_HOST": "127.0.0.1:1"}
    proc = await asyncio.create_subprocess_exec(
        exe, *_VERSION_ARGS[kind], stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.STDOUT, env=env
    )
    output, _ = await asyncio.wait_for(proc.communicate(), timeout=30)
    lines = [line for line in output.decode(errors="replace").splitlines() if line.strip()]
    if proc.returncode != 0:
        raise RuntimeError(lines[-1] if lines else f"exit code {proc.returncode}")
    line = next((ln for ln in lines if "client version" in ln), None) or next(
        (ln for ln in lines if "version" in ln), ""
    )
    return line.replace("Warning: ", "")


def _extract(archive_path: str, staging: str, unpacked: str) -> None:
    """Unpack one archive and merge its top folder (if it has a single one) into unpacked."""
    mode = "r:zst" if archive_path.endswith(".zst") else "r:*"
    with tarfile.open(archive_path, mode) as archive:
        archive.extractall(staging, filter="data")
    entries = os.listdir(staging)
    root = (
        os.path.join(staging, entries[0])
        if len(entries) == 1 and os.path.isdir(os.path.join(staging, entries[0]))
        else staging
    )
    for entry in os.listdir(root):
        os.replace(os.path.join(root, entry), os.path.join(unpacked, entry))


class Installer:
    """Single-flight engine install with a pollable status record."""

    def __init__(self) -> None:
        self.status: dict[str, Any] = {"active": False}

    def start(self, kind: str, build: str, variant: str) -> dict[str, Any]:
        if kind not in KINDS:
            return {"status": "error", "message": f"unknown engine {kind}"}
        if self.status.get("active"):
            return {"status": "error", "message": "An engine install is already running"}
        self.status = {
            "active": True,
            "kind": kind,
            "id": f"{build}-{variant}",
            "stage": "starting",
            "file": "",
            "completed": 0,
            "total": 0,
            "error": None,
        }
        asyncio.create_task(self._run(kind, build, variant))
        return {"status": "started", "id": self.status["id"]}

    async def _run(self, kind: str, build: str, variant: str) -> None:
        status = self.status
        target = os.path.join(_root(kind), status["id"])
        tmp = os.path.join(ENGINES_PATH, ".tmp", kind, status["id"])
        try:
            release = await _release(kind, build)
            match = next((v for v in (release or {}).get("variants", []) if v["variant"] == variant), None)
            if match is None:
                raise RuntimeError(f"{kind} {build} has no {variant} build")
            shutil.rmtree(tmp, ignore_errors=True)
            unpacked = os.path.join(tmp, "unpacked")
            os.makedirs(unpacked)
            status["total"] = match["size"]
            async with httpx.AsyncClient(timeout=_TIMEOUT, follow_redirects=True) as client:
                for asset in match["assets"]:
                    status.update(stage="download", file=asset["name"])
                    path = os.path.join(tmp, asset["name"])
                    await self._download(client, asset["url"], path)
                    status["stage"] = "extract"
                    await asyncio.to_thread(_extract, path, os.path.join(tmp, f"x-{asset['name']}"), unpacked)
                    os.remove(path)

            status["stage"] = "verify"
            version = await _version(kind, os.path.join(unpacked, _EXE[kind]))
            meta = {"build": build, "variant": variant, "version": version, "installed": time.time()}
            write_json(os.path.join(unpacked, _META), {**meta, "size": _dir_size(unpacked)})
            shutil.rmtree(target, ignore_errors=True)
            os.makedirs(_root(kind), exist_ok=True)
            os.replace(unpacked, target)
            if active_id(kind) is None:
                activate(kind, status["id"])
            status["stage"] = "done"
            logger.info(f"Installed {kind} engine {status['id']} ({version})")
        except Exception as e:
            status["error"] = str(e) or type(e).__name__
            logger.error(f"{kind} engine install {status['id']} failed: {status['error']}")
        finally:
            shutil.rmtree(tmp, ignore_errors=True)
            status["active"] = False

    async def _download(self, client: httpx.AsyncClient, url: str, dest: str) -> None:
        base = self.status["completed"]
        async with client.stream("GET", url) as response:
            response.raise_for_status()
            with open(dest, "wb") as fh:
                async for chunk in response.aiter_bytes(1 << 20):
                    fh.write(chunk)
                    self.status["completed"] = base + fh.tell()


installer = Installer()
