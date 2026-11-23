"""Minimal GGUF header reader: the metadata key/values, no tensors.

Enough for the model table and load decisions (architecture, context length,
quant, size label, chat template, pooling) without a gguf dependency. Arrays
(the tokenizer vocab is ~150k strings) are skipped by seeking, so a header
reads in well under a second; results are cached per (path, mtime, size).
"""

from __future__ import annotations

import os
import re
import struct
from typing import Any, BinaryIO

_MAGIC = b"GGUF"

# value type -> struct format for the fixed-size scalars
_SCALARS = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 7: "<?", 10: "<Q", 11: "<q", 12: "<d"}
_STRING, _ARRAY = 8, 9

# llama_ftype (general.file_type) -> label, for files whose name carries no quant
_FILE_TYPES = {
    0: "F32", 1: "F16", 2: "Q4_0", 3: "Q4_1", 7: "Q8_0", 8: "Q5_0", 9: "Q5_1",
    10: "Q2_K", 11: "Q3_K_S", 12: "Q3_K_M", 13: "Q3_K_L", 14: "Q4_K_S", 15: "Q4_K_M",
    16: "Q5_K_S", 17: "Q5_K_M", 18: "Q6_K", 19: "IQ2_XXS", 20: "IQ2_XS", 21: "Q2_K_S",
    22: "IQ3_XS", 23: "IQ3_XXS", 24: "IQ1_S", 25: "IQ4_NL", 26: "IQ3_S", 27: "IQ3_M",
    28: "IQ2_S", 29: "IQ2_M", 30: "IQ4_XS", 31: "IQ1_M", 32: "BF16", 36: "TQ1_0",
    37: "TQ2_0", 38: "MXFP4",
}  # fmt: skip

# encoder architectures that only make sense as embedding servers
_EMBED_ARCHS = {"bert", "nomic-bert", "nomic-bert-moe", "jina-bert-v2", "jina-bert-v3", "modern-bert", "neo-bert"}

_cache: dict[str, tuple[tuple[float, int], dict[str, Any]]] = {}


def _read(fh: BinaryIO, fmt: str) -> Any:
    size = struct.calcsize(fmt)
    data = fh.read(size)
    if len(data) != size:
        raise ValueError("truncated gguf header")
    return struct.unpack(fmt, data)[0]


def _string(fh: BinaryIO) -> str:
    return fh.read(_read(fh, "<Q")).decode("utf-8", errors="replace")


def _skip_array(fh: BinaryIO) -> None:
    item_type, count = _read(fh, "<I"), _read(fh, "<Q")
    if item_type in _SCALARS:
        fh.seek(struct.calcsize(_SCALARS[item_type]) * count, os.SEEK_CUR)
    elif item_type == _STRING:
        for _ in range(count):
            fh.seek(_read(fh, "<Q"), os.SEEK_CUR)
    elif item_type == _ARRAY:
        for _ in range(count):
            _skip_array(fh)
    else:
        raise ValueError(f"unknown gguf array type {item_type}")


def read_metadata(path: str) -> dict[str, Any]:
    """All scalar and string key/values of a gguf header (arrays omitted)."""
    stat = os.stat(path)
    key = (stat.st_mtime, stat.st_size)
    cached = _cache.get(path)
    if cached and cached[0] == key:
        return cached[1]

    meta: dict[str, Any] = {}
    with open(path, "rb", buffering=1 << 20) as fh:
        if fh.read(4) != _MAGIC:
            raise ValueError("not a gguf file")
        _read(fh, "<I")  # version
        _read(fh, "<Q")  # tensor count
        for _ in range(_read(fh, "<Q")):
            name = _string(fh)
            value_type = _read(fh, "<I")
            if value_type in _SCALARS:
                meta[name] = _read(fh, _SCALARS[value_type])
            elif value_type == _STRING:
                meta[name] = _string(fh)
            elif value_type == _ARRAY:
                _skip_array(fh)
            else:
                raise ValueError(f"unknown gguf value type {value_type}")
    _cache[path] = (key, meta)
    return meta


def summarize(path: str) -> dict[str, Any]:
    """The facts the UI and the process manager need, with safe fallbacks."""
    try:
        meta = read_metadata(path)
    except OSError, ValueError, struct.error:
        meta = {}
    arch = str(meta.get("general.architecture") or "")
    template = str(meta.get("tokenizer.chat_template") or "")
    quant = stem_and_quant(path)[1]
    if quant == UNTAGGED:
        quant = _FILE_TYPES.get(meta.get("general.file_type"), "")
    embedding = arch in _EMBED_ARCHS or f"{arch}.pooling_type" in meta
    return {
        "architecture": arch,
        "context_length": meta.get(f"{arch}.context_length"),
        "quant": quant,
        "size_label": str(meta.get("general.size_label") or ""),
        "embedding": embedding,
        "tools": "tools" in template,
        "thinking": any(marker in template for marker in ("<think>", "enable_thinking", "reasoning")),
        # built-in multi-token prediction layers (qwen35, glm4moe, deepseek, ...)
        "mtp": bool(meta.get(f"{arch}.nextn_predict_layers")),
    }


# ---------------------------------------------------------------------------
# File naming: which ggufs of a repo or folder form one model, which are its
# companions. Ported from missioncontrol (hfdl): group by (stem, quant) so
# sidecars in the same repo (mtp-*, dflash-*, *-MTP, mmproj-*) never merge into
# the main model's shards or show up as models of their own.

# the suffix group is greedy on purpose: Q2_K_XL, IQ1_S_XXS and UD-Q4_K_XL are
# different quants from Q2_K / IQ1_S / Q4_K
_FILE_QUANT_RE = re.compile(
    r"(?<![A-Za-z0-9])((?:UD-)?(?:I?Q\d+(?:_[A-Z0-9]{1,4}){0,3}|BF16|FP16|F16|FP32|F32|MXFP4(?:_[A-Z0-9]{1,4})?))(?![A-Za-z0-9])",
    re.IGNORECASE,
)
SPLIT_RE = re.compile(r"^(?P<base>.+?)[-_](?P<idx>\d{3,5})-of-(?P<total>\d{3,5})\.gguf$", re.IGNORECASE)
UNTAGGED = "UNTAGGED"


def stem_and_quant(path: str) -> tuple[str, str]:
    """'mtp-Qwen3-8B-Q8_0-00001-of-00002.gguf' -> ('mtp-Qwen3-8B', 'Q8_0')."""
    base = os.path.basename(path)
    split = SPLIT_RE.match(base)
    stem = split["base"] if split else base[:-5]
    matches = list(_FILE_QUANT_RE.finditer(stem))
    if not matches:
        return stem.strip("-_."), UNTAGGED
    last = matches[-1]
    before, after = stem[: last.start()].rstrip("-_."), stem[last.end() :].lstrip("-_.")
    cleaned = f"{before}-{after}".strip("-_.") if after else before
    return cleaned or stem, last[1].upper()


def primary_stem(stems: set[str], folder_name: str) -> str:
    """The main model's stem: the one named like the folder/repo, else the one most others contain."""
    if len(stems) <= 1:
        return next(iter(stems), "")
    repo_base = re.sub(r"(?i)[-_]?gguf$", "", folder_name).lower()
    for stem in stems:
        if stem.lower() == repo_base:
            return stem
    candidates = [s for s in stems if "mmproj" not in s.lower()] or list(stems)
    return min(
        candidates,
        key=lambda c: (-sum(1 for o in stems if o != c and c.lower() in o.lower()), len(c), c.lower()),
    )


# what makes a file a companion of a model rather than a variant of it; anything
# else in a name (AD, UD, i1, abliterated, a second quant) is a variant.
# drafters are companions even alone in a repo; "mtp" only next to a main model,
# since some repos name the model weights themselves "...-MTP-Preserved"
_DRAFTER_WORDS = {"dflash", "draft", "eagle", "eagle3", "dspark"}
_COMPANION_WORDS = _DRAFTER_WORDS | {"mtp", "projector"}


def _tokens(text: str) -> list[str]:
    return [t for t in re.split(r"[-_.]+", text) if t]


def _leftover(stem: str, main: str) -> str:
    """The stem without the main stem: 'Qwen3-8B-AD-IQ2_S' minus 'Qwen3-8B' -> 'AD-IQ2_S'."""
    if not main or main.lower() not in stem.lower():
        return stem
    rest = re.sub(re.escape(main), "", stem, count=1, flags=re.IGNORECASE)
    return re.sub(r"[-.]{2,}", "-", rest).strip("-_.")


def companion_tag(stem: str, main: str) -> str:
    """'' for a model (or a variant of it), else the companion tag ('mmproj', 'mtp', 'dflash', ...)."""
    words = {t.lower() for t in _tokens(stem)}
    if "mmproj" in words:
        return "mmproj"
    leftover = _leftover(stem, main)
    if leftover and leftover != stem and _COMPANION_WORDS & {t.lower() for t in _tokens(leftover)}:
        return leftover
    drafter = sorted(_DRAFTER_WORDS & words)
    return drafter[0] if drafter else ""


def group_files(paths: list[str], folder_name: str) -> list[dict[str, Any]]:
    """Group gguf paths into units: [{tag, stem, quant, variant, files}], files sorted.

    tag is '' for models; a model is one (stem, quant), split shards included.
    variant names a model unit within the group: the stem minus the main stem
    ('AD', 'AD-IQ2_S'), '' for the main stem itself, the whole stem for an
    unrelated model.
    """
    parsed = [(p, *stem_and_quant(p)) for p in paths]
    main = primary_stem({stem for _, stem, _ in parsed}, folder_name)
    groups: dict[tuple[str, str, str], list[str]] = {}
    for path, stem, quant in parsed:
        tag = companion_tag(stem, main)
        groups.setdefault((tag, "" if tag else stem, quant), []).append(path)
    return [
        {
            "tag": tag,
            "stem": stem,
            "quant": quant,
            "variant": "" if tag else _leftover(stem, main),
            "files": sorted(files),
        }
        for (tag, stem, quant), files in groups.items()
    ]
