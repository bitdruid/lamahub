<div align="center">

# <img src="https://raw.githubusercontent.com/creepytree/druidforms/main/assets/leaf_swatch.svg" width="42" alt="" align="absmiddle"> Lamahub

Mini webapp for running local GGUF models on llama.cpp and ollama

[![Docker Hub](https://img.shields.io/docker/pulls/bitdruid/lamahub?logo=docker&logoColor=white&label=docker%20pulls)](https://hub.docker.com/r/bitdruid/lamahub)

<a href="media/example.png"><img src="media/example.png" width="666" alt="Example"></a>

</div>

# about

Lamahub runs GGUF models on two local engines, [llama.cpp](https://github.com/ggml-org/llama.cpp)
and [Ollama](https://ollama.com), from one models folder, and serves them to apps and coding harnesses.

- install both engines from their official prebuilt releases with one click (CUDA included, no compiling)
- one models folder: every model can run on either engine, picked per model
- OpenAI- and Anthropic-compatible API at `/v1`, models start on demand
- browse HuggingFace GGUF repos and deploy any (sharded) quant, plus companion files (mmproj, mtp, …)
- pull from the Ollama registry by name — the weights land in the models folder too
- per-model llama.cpp start args, pins at a fixed context length, idle timeout and running-models cap
- chat with any model, view the application log, optional single-user login

# run

## docker

### get image
```bash
docker pull bitdruid/lamahub:latest
```
```bash
docker buildx build -t bitdruid/lamahub:latest . --load
```

### compose
```bash
docker-compose up -d
```

The compose file reserves the NVIDIA GPU, which needs the
[NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/) on the host.

## engines

On the **Engine** tab pick an engine (llama.cpp or ollama), a build and a variant (llama.cpp:
`cuda-13.5`, `cuda-12.8` for older drivers, `cpu`; ollama: the linux bundle with its CUDA runners)
and press Install. Builds land in `instance/engines/`; several can sit side by side, the active one
serves every model started afterwards. Lamahub runs them itself: one `llama-server` per loaded
llama.cpp model, one `ollama serve` for all ollama models, each on a localhost port.

## models

The `.gguf` files under `/models` (`MODELS_DIR`) are the models, grouped by name and quant: split
files count once, companion files (`mmproj-*`, `mtp-*`, `dflash-*`, …) belong to the models of their
folder. A folder holding one model is named after the folder.

- **Engine per model:** the Engine column of the Models tab. A model new to ollama is hashed once and
  *linked* into ollama's store — no copy. Ollama's delete only removes the link.
- **Deploy tab:** a quant downloads straight into `/models/<name>/`; companions show as separate rows
  and join an existing model's folder.
- **Ollama pull:** type a name (`qwen3:8b`) in the Models tab. Ollama downloads it, then the weights
  move into `/models/<name>/` and ollama keeps a link. Pulled models start on ollama; some registry
  models only run there.
- **Start args (llama.cpp):** the sliders button — flag/value rows, or paste a whole command line; applied after the default args from the
  Settings. File names resolve inside the model folder. Companion files are used automatically, by
  their gguf architecture: one vision projector → `--mmproj`, one drafter (dflash, eagle3, dspark, …)
  → `--spec-type draft-<type> --spec-draft-model <file>`, else built-in MTP layers →
  `--spec-type draft-mtp`. Your own flags override them (`--no-mmproj`, `--spec-type none`). The
  dialog shows the folder, each file's role and the full start line; saving restarts a running model.
- **Pins:** keep a model running, optionally at a fixed context (llama.cpp: a start arg; ollama: baked
  into the model as its default).
- **Settings** (Engine tab, stored in `instance/settings.json`): default llama.cpp args, idle timeout,
  running-models cap, and whether `/v1` loads a model on request (off: 503 until you load it).
  Managing VRAM is up to you: the navbar shows CPU / RAM / VRAM / disk usage, the rail the details,
  and a model that failed to start stays there in red with its error until you dismiss it.

## api (coding harnesses, apps)

`/v1` routes each request by its `model` field to the engine that model runs on — a model that is
not running is started first. Everything the engine speaks passes through, streaming included:

| Client | Base URL |
| ------ | -------- |
| OpenAI-compatible (chat completions, completions, embeddings, responses) | `http://<host>:5000/v1` |
| Anthropic-compatible (appends `/v1/messages` itself) | `http://<host>:5000` |

`GET /v1/models` lists the models. Generate a key on the Engine tab to require
`Authorization: Bearer <key>` (or `x-api-key: <key>`); without one the API is open, like a plain
llama-server or Ollama. The API is separate from the UI login.

## script
```bash
bash start.sh [options]
```

Options:

- `-m, --models-dir DIR` - GGUF models folder (default: `instance/models`)
- `-b, --base-path PATH` - Public base path when hosting under a subdirectory (example: `/subdir1/app`)
- `-u, --login-user USER` - Enable login with this username
- `-w, --login-pw PW` - Password for the login user
- `-t, --login-timeout MIN` - Session idle timeout in minutes (default: 60)
- `--help` - Show help message

## cli

Requires Python >= 3.14.

```bash
pipx install .
# or: uv tool install .
lamahub
```

Options:

- `--host HOST` - Interface to bind the UI server to (default: 0.0.0.0)
- `--port PORT` - Port for the UI server (default: 5000)
- `--models-dir DIR` - GGUF models folder (`MODELS_DIR`)
- `--base-path PATH` - Public base path when hosting under a subdirectory (example: `/subdir1/app`)
- `--login-user USER` - Enable login with this username (requires `--login-pw`)
- `--login-pw PW` - Password for the login user (requires `--login-user`)
- `--login-timeout MIN` - Session idle timeout in minutes (default: 60)
- `--reload` - Auto-reload on code changes (development only)

## envs

Everything tuned while the app runs lives in the UI; envs are only for the deployment.

| Variable        | Default                                        | Description                                                                                                         |
| --------------- | ---------------------------------------------- | ------------------------------------------------------------------------------------------------------------------- |
| `MODELS_DIR`    | `/models` (docker), else `INSTANCE_DIR/models` | The GGUF models folder.                                                                                             |
| `BASE_PATH`     | _(empty)_                                      | Public base path when hosting under a subdirectory (example: `/subdir1/app`)                                        |
| `FIXED_MODELS`  | _(empty)_                                      | Comma-separated models kept running and locked in the UI; append `@<ctx>` to pin a context (example: `qwen3-8b@32768`). |
| `HF_TOKEN`      | _(empty)_                                      | Optional HuggingFace token: raises API/download rate limits and unlocks gated repos.                                |
| `LOG_LEVEL`     | `INFO`                                         | `DEBUG`, `INFO`, `WARNING`, `ERROR`, or `CRITICAL`. `DEBUG` adds engine output and periodic fetches.                |
| `INSTANCE_DIR`  | `instance/` inside the package                 | Directory for instance data (log, settings, pins, engines, ollama's link store).                                    |
| `LOGIN`         | `false`                                        | Set to `true` to require login with `LOGIN_USER` / `LOGIN_PW`. Sessions are in-memory only.                         |
| `LOGIN_USER`    | _(empty)_                                      | Username for the login                                                                                              |
| `LOGIN_PW`      | _(empty)_                                      | Password for the login                                                                                              |
| `LOGIN_TIMEOUT` | `60`                                           | Session idle timeout in minutes                                                                                     |

## volumes

| Volume                        | Description                                                                 |
| ----------------------------- | --------------------------------------------------------------------------- |
| `INSTANCE_DIR` (e.g. `/data`) | Instance data: log, settings, pins, engines, ollama's link store.           |
| `MODELS_DIR` (e.g. `/models`) | The GGUF models of both engines.                                            |

---

> **Disclaimer:** fully agentic project — built entirely by AI against the [druidforms](https://github.com/creepytree/druidforms) design framework (see [AGENTS.md](AGENTS.md)).
