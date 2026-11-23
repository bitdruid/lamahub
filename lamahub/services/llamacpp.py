"""Local llama.cpp backend: one llama-server process per loaded model.

Lamahub owns the lifecycle natively — models are gguf files under MODELS_PATH,
loading starts a ``llama-server`` child on a free localhost port, unloading
stops it — and talks to each process over its HTTP API only for health, props
and inference. Context length, mmproj and embedding mode are start arguments,
so changing a pin's context restarts that one process.

Models are found here (``scan_models``) for both engines; services/models.py
dispatches each one to llama.cpp or ollama. Answers use ollama's JSON shapes
(/api/ps, /api/show, /api/chat stream) so the frontend parses one format. The
/v1 gateway uses ``ensure_running`` + ``use`` to route clients to a process.
"""

from __future__ import annotations

import asyncio
import json
import os
import re
import shlex
import socket
import time
from collections import deque
from contextlib import asynccontextmanager, suppress
from dataclasses import dataclass, field
from typing import Any

import httpx

from lamahub.config import MODELS_PATH
from lamahub.extensions import logger
from lamahub.services import engines, failures, fixed_store, gguf, model_store, settings
from lamahub.services.ollama import KIND_CHAT, KIND_EMBED, MODEL_KINDS

_MMPROJ_FLAGS = {"--mmproj", "-mm", "--mmproj-url", "-mmu", "--no-mmproj"}
_LOAD_TIMEOUT = 900.0  # a large model from a slow disk takes minutes
_STOP_GRACE = 15.0


class ModelNotFound(LookupError):
    pass


@dataclass(frozen=True)
class _Model:
    name: str
    path: str  # the gguf llama-server opens (first shard of a split)
    files: tuple[str, ...]  # every file that belongs to the model
    companions: tuple[str, ...]  # mmproj/mtp/... files next to it, usable in its args
    mmproj: str | None  # auto --mmproj: only when exactly one sits next to the model
    size: int
    mtime: float
    own_dir: str | None  # set when the model owns its folder (delete removes it)

    @property
    def folder(self) -> str:
        return os.path.dirname(self.path)


@dataclass
class _Proc:
    model: _Model
    port: int
    ctx: int | None
    kind: str
    process: asyncio.subprocess.Process
    started: float = field(default_factory=time.time)
    last_used: float = field(default_factory=time.time)
    state: str = "loading"  # loading -> ready | exited
    busy: int = 0
    n_ctx: int | None = None
    stopping: bool = False
    ready: asyncio.Event = field(default_factory=asyncio.Event)
    tail: deque = field(default_factory=lambda: deque(maxlen=40))

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.port}"


def scan_models() -> dict[str, _Model]:
    """gguf models under MODELS_PATH by name.

    Files are grouped like HF variants (gguf.group_files): a model is one
    stem+quant with its split shards, companions (mmproj, mtp, ...) are not
    models but belong to the models of their folder. A folder holding one
    model is named after the folder (how deploys lay them out); loose files and
    folders with several models use the file stem. Dot-folders (in-flight
    deploys) are skipped.
    """
    models: dict[str, _Model] = {}
    if not os.path.isdir(MODELS_PATH):
        return models
    for root, dirs, files in os.walk(MODELS_PATH):
        dirs[:] = sorted(d for d in dirs if not d.startswith("."))
        paths = [os.path.join(root, f) for f in sorted(files) if f.lower().endswith(".gguf")]
        if not paths:
            continue
        units = gguf.group_files(paths, os.path.basename(root))
        companions = tuple(f for u in units if u["tag"] for f in u["files"])
        mmprojs = [f for u in units if u["tag"] == "mmproj" for f in u["files"]]
        mains = [u for u in units if not u["tag"]]
        rel = os.path.relpath(root, MODELS_PATH)
        for unit in mains:
            first = unit["files"][0]
            split = gguf.SPLIT_RE.match(os.path.basename(first))
            if split and int(split["idx"]) != 1:
                continue  # split without its first shard
            alone = rel != "." and len(mains) == 1
            stem = split["base"] if split else os.path.basename(first)[:-5]
            name = rel if alone else (stem if rel == "." else f"{rel}/{stem}")
            stats = [os.stat(p) for p in unit["files"]]
            models[name] = _Model(
                name=name,
                path=first,
                files=tuple(unit["files"]),
                companions=companions,
                mmproj=mmprojs[0] if len(mmprojs) == 1 else None,
                size=sum(st.st_size for st in stats),
                mtime=max(st.st_mtime for st in stats),
                own_dir=root if alone else None,
            )
    return models


def resolve_args(lines: list[str], folder: str) -> list[str]:
    """Split arg lines; values naming a file in the model folder (any case) become absolute paths."""
    try:
        files = {name.lower(): name for name in os.listdir(folder)}
    except OSError:
        files = {}
    tokens = [token for line in lines for token in shlex.split(line)]
    return [
        os.path.join(folder, files[t.lower()]) if not t.startswith("-") and t.lower() in files else t for t in tokens
    ]


def _failure(proc: "_Proc") -> str:
    """The last error lines of a process (llama.cpp tags them ' E '), else its last line."""
    errors = [ln for ln in proc.tail if re.search(r"\sE\s", ln) and "exiting due to" not in ln]
    return " | ".join(errors[-2:]) or next((ln for ln in reversed(proc.tail) if ln.strip()), "no output")


# companion gguf architecture -> what it is; a drafter maps to its --spec-type
_VISION_ARCHS = {"clip"}
_DRAFTER_ARCHS = {"dflash", "dflash2", "eagle3", "dspark", "lilicorr", "mtp"}
_SPEC_FLAGS = {"--spec-type", "--spec-draft-model", "-md", "--model-draft"}


def companion_role(path: str) -> tuple[str, str] | None:
    """('vision', '') or ('draft', 'draft-<type>') for a companion file, None when unknown.

    The gguf architecture decides; the file name is the fallback for headers that say nothing.
    """
    arch = gguf.summarize(path)["architecture"].lower()
    words = {t.lower() for t in re.split(r"[-_.]+", os.path.basename(path))}
    if arch in _VISION_ARCHS or "mmproj" in words:
        return ("vision", "")
    drafter = arch if arch in _DRAFTER_ARCHS else next(iter(sorted(_DRAFTER_ARCHS & words)), None)
    return ("draft", f"draft-{drafter}") if drafter else None


def companion_args(model: "_Model", extra: list[str]) -> dict[str, Any]:
    """What the companions (and built-in MTP) add on their own, unless the args already decide it.

    One file per role is used automatically; several of a kind are left to the user.
    Returns {"args": [...flags it adds...], "notes": ["2 drafters: pick one ...", ...]}.
    """
    roles: dict[str, list[tuple[str, str]]] = {"vision": [], "draft": []}
    for path in model.companions:
        if role := companion_role(path):
            roles[role[0]].append((path, role[1]))
    args, notes = [], []
    vision = roles["vision"]
    if not _MMPROJ_FLAGS & set(extra):
        if len(vision) == 1:
            args += ["--mmproj", vision[0][0]]
        elif vision:
            notes.append(f"{len(vision)} vision projectors: pick one with --mmproj")
    if not _SPEC_FLAGS & set(extra):
        drafters = roles["draft"]
        if len(drafters) == 1:
            path, spec = drafters[0]
            args += ["--spec-type", spec, "--spec-draft-model", path]
        elif drafters:
            notes.append(f"{len(drafters)} drafters: pick one with --spec-type + --spec-draft-model")
        elif gguf.summarize(model.path)["mtp"]:
            args += ["--spec-type", "draft-mtp"]
    return {"args": args, "notes": notes}


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def details(model: _Model) -> dict[str, Any]:
    info = gguf.summarize(model.path)
    return {
        "format": "gguf",
        "family": info["architecture"],
        "parameter_size": info["size_label"],
        "quantization_level": info["quant"],
    }


def _image_url(data: str) -> str:
    """Data URL for an ollama-style raw base64 image (mime sniffed from the magic)."""
    mime = "image/jpeg" if data.startswith("/9j/") else "image/webp" if data.startswith("UklGR") else "image/png"
    return f"data:{mime};base64,{data}"


def _openai_messages(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Ollama chat messages (images as raw base64 lists) to OpenAI content parts."""
    out = []
    for message in messages:
        images = message.get("images") or []
        converted = {k: v for k, v in message.items() if k != "images"}
        if images:
            converted["content"] = [{"type": "text", "text": message.get("content") or ""}] + [
                {"type": "image_url", "image_url": {"url": _image_url(img)}} for img in images
            ]
        out.append(converted)
    return out


def _sampling(options: dict[str, Any] | None) -> dict[str, Any]:
    """Ollama options to OpenAI/llama.cpp sampling fields (num_ctx is load-time, dropped)."""
    options = options or {}
    body = {k: options[k] for k in ("temperature", "top_k", "top_p", "repeat_penalty", "seed") if k in options}
    if (options.get("num_predict") or 0) > 0:
        body["max_tokens"] = options["num_predict"]
    return body


class LlamaCppService:
    """Process manager + ollama-shaped API for the local llama.cpp engine."""

    def __init__(self) -> None:
        self._procs: dict[str, _Proc] = {}
        self._locks: dict[str, asyncio.Lock] = {}
        self._missing_warned: set[str] = set()
        self._retry_at: dict[str, float] = {}  # pinned models that failed to start

    # -- models -----------------------------------------------------------

    def resolve(self, name: str) -> _Model:
        """Model by name; tolerates the :latest suffix pins carry."""
        models = scan_models()
        model = models.get(name) or models.get(name.removesuffix(":latest"))
        if model is None:
            raise ModelNotFound(f"model '{name}' not found in {MODELS_PATH}")
        return model

    def _pin(self, name: str) -> dict[str, Any] | None:
        return fixed_store.fixed_entry(name)

    def _kind(self, model: _Model, kind: str | None) -> str:
        if kind in MODEL_KINDS:
            return kind
        return KIND_EMBED if gguf.summarize(model.path)["embedding"] else KIND_CHAT

    # -- processes --------------------------------------------------------

    def _args(self, server: str, model: _Model, port: int, ctx: int | None, kind: str) -> list[str]:
        """Base args, the companions' automatic args, the default args (settings), the model's own."""
        extra = resolve_args(settings.get()["default_args"] + model_store.get(model.name)["args"], model.folder)
        args = [server, "-m", model.path, "--host", "127.0.0.1", "--port", str(port)]
        args += ["--alias", model.name, "--jinja"]
        if ctx:
            args += ["-c", str(ctx)]
        if kind == KIND_EMBED:
            args.append("--embeddings")
        else:
            args += companion_args(model, extra)["args"]
        return args + extra

    async def _spawn(self, model: _Model, ctx: int | None, kind: str) -> _Proc:
        server = engines.exe_path(engines.LLAMACPP)
        if server is None:
            raise RuntimeError("no llama.cpp engine installed (Engine tab)")
        port = _free_port()
        args = self._args(server, model, port, ctx, kind)
        logger.info(f"Starting llama-server for {model.name} (ctx={ctx or 'auto'}, kind={kind}, port={port})")
        logger.debug(f"llama-server args: {shlex.join(args)}")
        process = await asyncio.create_subprocess_exec(
            *args,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.STDOUT,
            start_new_session=True,
            limit=1 << 20,
        )
        proc = _Proc(model=model, port=port, ctx=ctx, kind=kind, process=process)
        self._procs[model.name] = proc
        asyncio.create_task(self._pump(proc))
        asyncio.create_task(self._probe(proc))
        return proc

    async def _pump(self, proc: _Proc) -> None:
        """Drain the process output (a full pipe would block it) until it exits."""
        assert proc.process.stdout is not None
        while True:
            try:
                raw = await proc.process.stdout.readline()
            except ValueError:  # over-long line
                raw = await proc.process.stdout.read(1 << 16)
            if not raw:
                break
            line = raw.decode(errors="replace").rstrip()
            proc.tail.append(line)
            logger.debug(f"[llama {proc.model.name}] {line}")
        code = await proc.process.wait()
        if not proc.stopping:
            logger.error(f"llama-server for {proc.model.name} exited with code {code}: {_failure(proc)}")
            failures.record(proc.model.name, _failure(proc))
        proc.state = "exited"
        proc.ready.set()
        if self._procs.get(proc.model.name) is proc:
            del self._procs[proc.model.name]

    async def _probe(self, proc: _Proc) -> None:
        """Poll /health until the model is loaded, then read the real context."""
        deadline = time.monotonic() + _LOAD_TIMEOUT
        async with httpx.AsyncClient(timeout=5.0) as client:
            while proc.process.returncode is None and time.monotonic() < deadline:
                with suppress(httpx.HTTPError):
                    if (await client.get(f"{proc.url}/health")).status_code == 200:
                        with suppress(httpx.HTTPError, ValueError):
                            props = (await client.get(f"{proc.url}/props")).json()
                            proc.n_ctx = (props.get("default_generation_settings") or {}).get("n_ctx") or props.get(
                                "n_ctx"
                            )
                        proc.state = "ready"
                        failures.clear(proc.model.name)
                        proc.ready.set()
                        logger.info(f"llama-server ready: {proc.model.name} (ctx={proc.n_ctx})")
                        return
                await asyncio.sleep(0.5)
        if proc.process.returncode is None:
            logger.error(f"llama-server for {proc.model.name} not ready after {_LOAD_TIMEOUT:.0f}s; stopping")
            failures.record(proc.model.name, f"not ready after {_LOAD_TIMEOUT:.0f}s")
            await self._stop(proc)

    async def _stop(self, proc: _Proc) -> None:
        proc.stopping = True
        if proc.process.returncode is None:
            proc.process.terminate()
            try:
                await asyncio.wait_for(proc.process.wait(), timeout=_STOP_GRACE)
            except asyncio.TimeoutError:
                proc.process.kill()
                await proc.process.wait()
        if self._procs.get(proc.model.name) is proc:
            del self._procs[proc.model.name]
        logger.info(f"Stopped llama-server for {proc.model.name}")

    async def _evict_for(self, incoming: str) -> None:
        """Make room under the max_models setting by stopping the least recently used idle model."""
        limit = settings.get()["max_models"]
        while limit and len(self._procs) >= limit:
            idle = [p for n, p in self._procs.items() if n != incoming and not p.busy and not self._pin(n)]
            if not idle:
                logger.warning(f"max_models={limit} reached and nothing evictable; starting {incoming} anyway")
                return
            victim = min(idle, key=lambda p: p.last_used)
            logger.info(f"Evicting {victim.model.name} to make room for {incoming}")
            await self._stop(victim)

    async def ensure_running(self, name: str, ctx: int | None = None, kind: str | None = None) -> _Proc:
        """The model's ready process, started (at its pin's ctx/kind) when needed.

        Explicit ctx/kind restart a process that runs with different ones; without
        them a running process is reused as is.
        """
        model = self.resolve(name)
        pin = self._pin(model.name)
        want_ctx = ctx if ctx is not None else (pin or {}).get("num_ctx")
        want_kind = self._kind(model, kind or (pin or {}).get("kind"))
        lock = self._locks.setdefault(model.name, asyncio.Lock())
        async with lock:
            proc = self._procs.get(model.name)
            explicit = ctx is not None or kind is not None
            if proc and explicit and (proc.ctx != want_ctx or proc.kind != want_kind):
                await self._stop(proc)
                proc = None
            if proc is None:
                await self._evict_for(model.name)
                proc = await self._spawn(model, want_ctx, want_kind)
        await proc.ready.wait()
        if proc.state != "ready":
            raise RuntimeError(f"llama-server for {model.name} failed to start: {_failure(proc)}")
        return proc

    @asynccontextmanager
    async def use(self, proc: _Proc):
        """Mark a process busy for a request (idle reaper and eviction skip it)."""
        proc.busy += 1
        proc.last_used = time.time()
        try:
            yield proc
        finally:
            proc.busy -= 1
            proc.last_used = time.time()

    async def shutdown(self) -> None:
        await asyncio.gather(*(self._stop(p) for p in list(self._procs.values())), return_exceptions=True)

    async def keep_pins(self) -> None:
        """Keep every llama.cpp pin running at its ctx (called by the keeper loop)."""
        if engines.exe_path(engines.LLAMACPP) is None:
            return
        for entry in fixed_store.effective_fixed_models():
            try:
                model = self.resolve(entry["name"])
            except ModelNotFound:
                if entry["name"] not in self._missing_warned:
                    self._missing_warned.add(entry["name"])
                    logger.warning(f"Fixed model {entry['name']} is not in {MODELS_PATH}")
                continue
            if model_store.get(model.name)["engine"] != engines.LLAMACPP:
                continue
            proc = self._procs.get(model.name)
            if proc and (proc.ctx == entry["num_ctx"] or proc.busy):
                continue
            if self._retry_at.get(model.name, 0) > time.time():
                continue
            if proc is None:
                logger.info(f"Keeping fixed model resident: starting {model.name}")
            try:
                await self.ensure_running(model.name, ctx=entry["num_ctx"], kind=entry.get("kind"))
                self._retry_at.pop(model.name, None)
            except Exception as e:
                # a pin that cannot start (oom, broken file) retries every 5 min, not every pass
                self._retry_at[model.name] = time.time() + 300
                failures.record(model.name, str(e), retry_at=self._retry_at[model.name])
                logger.error(f"Fixed model {model.name} failed to start, retrying in 5 min: {e}")

    async def reap_idle(self) -> None:
        """Stop unpinned models idle longer than the idle_timeout setting."""
        minutes = settings.get()["idle_timeout"]
        if not minutes:
            return
        now = time.time()
        for name, proc in list(self._procs.items()):
            if not proc.busy and not self._pin(name) and now - proc.last_used > minutes * 60:
                logger.info(f"Stopping {name}: idle for {minutes} min")
                await self._stop(proc)

    # -- ollama-shaped answers --

    async def get_running_models(self) -> dict[str, Any]:
        running = []
        for proc in self._procs.values():
            entry = {
                "name": proc.model.name,
                "model": proc.model.name,
                "size": proc.model.size,
                "context_length": proc.n_ctx or proc.ctx,
                "details": details(proc.model),
                "status": proc.state,
            }
            running.append(entry)
        return {"models": running}

    async def show_model_info(self, name: str) -> dict[str, Any]:
        try:
            model = self.resolve(name)
        except ModelNotFound as e:
            return {"error": str(e)}
        info = gguf.summarize(model.path)
        capabilities = ["embedding"] if info["embedding"] else ["completion"]
        capabilities += [cap for cap in ("tools", "thinking") if info[cap] and not info["embedding"]]
        if not info["embedding"] and (
            "--mmproj" in companion_args(model, [])["args"]
            or {"--mmproj", "-mm"} & set(resolve_args(model_store.get(model.name)["args"], model.folder))
        ):
            capabilities.append("vision")
        arch = info["architecture"]
        return {
            "capabilities": capabilities,
            "details": details(model),
            "model_info": {"general.architecture": arch, f"{arch}.context_length": info["context_length"]},
            "files": [os.path.relpath(p, MODELS_PATH) for p in model.files],
            "companions": [os.path.basename(p) for p in model.companions],
        }

    async def get_model_max_ctx(self, name: str) -> int | None:
        with suppress(ModelNotFound):
            return gguf.summarize(self.resolve(name).path)["context_length"]
        return None

    async def load_model(self, name: str, kind: str | None = None) -> dict[str, Any]:
        try:
            await self.ensure_running(name, kind=kind)
            return {"status": "success", "message": f"Model {name} loaded"}
        except Exception as e:
            logger.error(f"Error loading model {name}: {e}")
            return {"status": "error", "message": str(e)}

    async def unload_model(self, name: str) -> dict[str, Any]:
        with suppress(ModelNotFound):
            name = self.resolve(name).name
        proc = self._procs.get(name)
        if proc is None:
            return {"status": "error", "message": f"Model {name} is not running"}
        await self._stop(proc)
        return {"status": "success", "message": f"Model {name} unloaded"}

    def running_names(self) -> set[str]:
        return set(self._procs)

    async def stop(self, name: str) -> bool:
        """Stop the model's process if it runs; True when one was stopped."""
        proc = self._procs.get(name)
        if proc is None:
            return False
        await self._stop(proc)
        return True

    async def restart_if_running(self, name: str) -> None:
        """Pick up changed start args: restart the model when it runs (errors logged only)."""
        proc = self._procs.get(name)
        if proc is None:
            return
        async with self._locks.setdefault(name, asyncio.Lock()):
            await self._stop(proc)
        try:
            await self.ensure_running(name)
        except Exception as e:
            logger.error(f"Error restarting {name} with new args: {e}")

    async def apply_pin(self, name: str, num_ctx: int | None, kind: str | None) -> None:
        """(Re)start a just-pinned model at its context; errors are logged only."""
        try:
            await self.ensure_running(name, ctx=num_ctx, kind=kind)
        except Exception as e:
            logger.error(f"Error starting pinned model {name}: {e}")

    async def _openai_stream(self, name: str, path: str, body: dict[str, Any]):
        """Start the model if needed, POST a streaming request, yield parsed chunks."""
        proc = await self.ensure_running(name)
        async with self.use(proc), httpx.AsyncClient(timeout=httpx.Timeout(None, connect=10.0)) as client:
            async with client.stream("POST", f"{proc.url}{path}", json={**body, "stream": True}) as response:
                if response.status_code >= 400:
                    text = (await response.aread()).decode(errors="replace")
                    with suppress(ValueError, AttributeError):
                        text = json.loads(text)["error"]["message"]
                    raise RuntimeError(text)
                async for line in response.aiter_lines():
                    if line.startswith("data: ") and line[6:].strip() != "[DONE]":
                        with suppress(ValueError):
                            yield json.loads(line[6:])

    async def chat_stream(
        self,
        name: str,
        messages: list[dict[str, Any]],
        options: dict[str, Any] | None = None,
        think: bool = False,
        tools: list[dict[str, Any]] | None = None,
    ):
        """OpenAI chat stream re-emitted as ollama /api/chat lines."""
        body: dict[str, Any] = {
            "messages": _openai_messages(messages),
            "chat_template_kwargs": {"enable_thinking": bool(think)},
            **_sampling(options),
        }
        if tools:
            body["tools"] = tools
        calls: dict[int, dict[str, Any]] = {}
        finish = None
        try:
            async for chunk in self._openai_stream(name, "/v1/chat/completions", body):
                choice = (chunk.get("choices") or [{}])[0]
                delta = choice.get("delta") or {}
                finish = choice.get("finish_reason") or finish
                for call in delta.get("tool_calls") or []:
                    slot = calls.setdefault(call.get("index", 0), {"name": "", "arguments": ""})
                    function = call.get("function") or {}
                    slot["name"] += function.get("name") or ""
                    slot["arguments"] += function.get("arguments") or ""
                content, thinking = delta.get("content") or "", delta.get("reasoning_content") or ""
                if content or thinking:
                    message = {"role": "assistant", "content": content, "thinking": thinking}
                    yield json.dumps({"model": name, "message": message, "done": False})
            final: dict[str, Any] = {"role": "assistant", "content": ""}
            if calls:
                final["tool_calls"] = [
                    {"function": {"name": c["name"], "arguments": _json_or_text(c["arguments"])}}
                    for c in calls.values()
                ]
            yield json.dumps({"model": name, "message": final, "done": True, "done_reason": finish})
        except Exception as e:
            logger.error(f"Error chatting with model {name}: {e}")
            yield json.dumps({"error": str(e)})


def _json_or_text(raw: str) -> Any:
    try:
        return json.loads(raw)
    except ValueError:
        return raw


llamacpp_service = LlamaCppService()
