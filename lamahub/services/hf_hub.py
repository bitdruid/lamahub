"""HuggingFace Hub browse: GGUF repo search and per-repo quant families.

Uses HF's official public API (no scraping). A repo's .gguf files are grouped
into variants — one quant of the model (single file or all shards of a split),
or a companion file (mmproj, mtp, dflash, ...) — which is the unit hf_deploy
deploys.
"""

import os
import time
from typing import Any
from urllib.parse import parse_qs, urlparse

import httpx

from lamahub.env import env
from lamahub.extensions import logger
from lamahub.services import gguf

HF_BASE = "https://huggingface.co"

# small TTL caches so repeated searches/expands don't re-hit HF
_search_cache: dict[tuple[str, str], tuple[float, dict]] = {}
_quants_cache: dict[str, tuple[float, list[dict]]] = {}
_SEARCH_TTL = 90.0
_QUANTS_TTL = 600.0


def hf_headers() -> dict[str, str]:
    headers = {"User-Agent": "lamahub"}
    if env.hf_token:
        headers["Authorization"] = f"Bearer {env.hf_token}"
    return headers


def _variants(siblings: list[dict], repo: str) -> list[dict]:
    """A repo's deployable units: main quants first (by size), then companions.

    Each: {family, base, label, tag, shards: [{name, size}], total_size}. family is
    the stable key (Q4_K_M, mtp-Q8_0, mmproj-F16); base is the pre-1.4 family key
    (path without the shard suffix), still accepted for staged redeploys. tag ''
    is a model; anything else (mmproj, mtp, dflash) is a companion file.
    """
    sizes = {s["rfilename"]: s.get("size") or 0 for s in siblings if s.get("rfilename", "").lower().endswith(".gguf")}
    # one file per basename: a repo carrying the same shards at the root and in a
    # subfolder would otherwise download them twice
    by_base: dict[str, str] = {}
    for path in sorted(sizes):
        base = os.path.basename(path)
        if base not in by_base or "/" not in path:
            by_base[base] = path
    units = gguf.group_files(list(by_base.values()), repo.split("/")[-1])
    variants = []
    for unit in units:
        quant = "" if unit["quant"] == gguf.UNTAGGED else unit["quant"]
        head = unit["tag"] or unit["variant"]
        family = "-".join(part for part in (head, quant) if part) or unit["stem"]
        first = unit["files"][0]
        split = gguf.SPLIT_RE.match(os.path.basename(first))
        variants.append(
            {
                "family": family,
                "base": os.path.join(os.path.dirname(first), split["base"]) if split else first[:-5],
                "label": family.replace("-", " ") if unit["tag"] else family,
                "tag": unit["tag"],
                "shards": [{"name": f, "size": sizes[f]} for f in unit["files"]],
                "total_size": sum(sizes[f] for f in unit["files"]),
            }
        )
    variants.sort(key=lambda v: (bool(v["tag"]), v["total_size"], v["family"]))
    return variants


async def search_models(query: str, cursor: str = "") -> dict[str, Any]:
    """Search GGUF repos on HF; returns {items, next_cursor}.

    filter=gguf keeps it to Ollama-ingestible repos; HF's search param is a
    native token-AND over the repo id (so "qwen 122" works). Pagination is
    cursor-based via the response Link header. Cached briefly per (query,
    cursor) — searches only fire on an explicit button/Enter, no debounce.
    """
    cache_key = (query, cursor)
    cached = _search_cache.get(cache_key)
    if cached and cached[0] > time.time():
        return cached[1]

    params: dict[str, str] = {
        "filter": "gguf",
        "sort": "downloads",
        "direction": "-1",
        "limit": "30",
        "full": "true",
    }
    if query:
        params["search"] = query
    if cursor:
        params["cursor"] = cursor

    try:
        async with httpx.AsyncClient(timeout=30, follow_redirects=True) as client:
            response = await client.get(f"{HF_BASE}/api/models", params=params, headers=hf_headers())
            response.raise_for_status()
    except Exception as e:
        logger.error(f"HF search failed: {e}")
        return {"items": [], "next_cursor": "", "error": str(e)}

    next_cursor = ""
    next_link = response.links.get("next", {}).get("url", "")
    if next_link:
        next_cursor = parse_qs(urlparse(next_link).query).get("cursor", [""])[0]

    items = []
    for model in response.json():
        variants = _variants(model.get("siblings") or [], model.get("id") or "")
        if not variants:
            continue
        items.append(
            {
                "id": model.get("id") or model.get("modelId"),
                "author": model.get("author") or "",
                "downloads": model.get("downloads") or 0,
                "likes": model.get("likes") or 0,
                "updated": model.get("lastModified") or "",
                "pipeline": model.get("pipeline_tag") or "",
                "gated": bool(model.get("gated")),
                "quant_count": sum(1 for v in variants if not v["tag"]),
            }
        )

    result = {"items": items, "next_cursor": next_cursor}
    _search_cache[cache_key] = (time.time() + _SEARCH_TTL, result)
    logger.info(f"HF search '{query}' -> {len(items)} repos (cursor={'yes' if cursor else 'no'})")
    return result


async def repo_quants(repo: str) -> list[dict]:
    """A repo's variants (see _variants) with real byte sizes (?blobs=true), cached."""
    cached = _quants_cache.get(repo)
    if cached and cached[0] > time.time():
        return cached[1]

    try:
        async with httpx.AsyncClient(timeout=30, follow_redirects=True) as client:
            response = await client.get(f"{HF_BASE}/api/models/{repo}", params={"blobs": "true"}, headers=hf_headers())
            response.raise_for_status()
    except Exception as e:
        logger.error(f"HF repo quants failed for {repo}: {e}")
        return []

    quants = _variants(response.json().get("siblings") or [], repo)
    _quants_cache[repo] = (time.time() + _QUANTS_TTL, quants)
    logger.info(f"HF repo {repo}: {len(quants)} variants")
    return quants
