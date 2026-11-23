"""Host resources for the rail tile: cpu, ram, vram per GPU, disk of the models folder.

Read straight from /proc and NVML (libnvidia-ml over ctypes, shipped with the
NVIDIA driver; mounted into docker by ``gpus: all``) — no psutil or pynvml.
Inside a container /proc/stat and /proc/meminfo report the host, which is what
an admin wants to see. Without NVML the GPU list is simply empty.
"""

from __future__ import annotations

import ctypes
import os
import shutil
from typing import Any

from lamahub.config import MODELS_PATH

_nvml_lib: ctypes.CDLL | None = None
_nvml_failed = False
_last_cpu: tuple[int, int] | None = None  # (busy, total) jiffies of the previous call


class _Memory(ctypes.Structure):
    _fields_ = [("total", ctypes.c_ulonglong), ("free", ctypes.c_ulonglong), ("used", ctypes.c_ulonglong)]


def _cpu_percent() -> float | None:
    """Busy share since the previous call (None on the first one)."""
    global _last_cpu
    with open("/proc/stat", encoding="ascii") as fh:
        values = [int(v) for v in fh.readline().split()[1:]]
    idle = values[3] + (values[4] if len(values) > 4 else 0)  # idle + iowait
    total = sum(values[:8])
    sample, previous, _last_cpu = (total - idle, total), _last_cpu, (total - idle, total)
    if previous is None or sample[1] == previous[1]:
        return None
    return round(100 * (sample[0] - previous[0]) / (sample[1] - previous[1]), 1)


def _memory() -> dict[str, int]:
    info = {}
    with open("/proc/meminfo", encoding="ascii") as fh:
        for line in fh:
            key, _, rest = line.partition(":")
            info[key] = int(rest.split()[0]) * 1024
    return {"used": info["MemTotal"] - info.get("MemAvailable", info["MemFree"]), "total": info["MemTotal"]}


def _nvml() -> ctypes.CDLL | None:
    """The initialized NVML library, or None without an NVIDIA driver (tried once)."""
    global _nvml_lib, _nvml_failed
    if _nvml_lib is None and not _nvml_failed:
        try:
            lib = ctypes.CDLL("libnvidia-ml.so.1")
            _nvml_lib, _nvml_failed = (lib, False) if lib.nvmlInit_v2() == 0 else (None, True)
        except OSError:
            _nvml_failed = True
    return _nvml_lib


def _gpus() -> list[dict[str, Any]]:
    lib = _nvml()
    count = ctypes.c_uint()
    if lib is None or lib.nvmlDeviceGetCount_v2(ctypes.byref(count)) != 0:
        return []
    result = []
    for index in range(count.value):
        handle, memory, name = ctypes.c_void_p(), _Memory(), ctypes.create_string_buffer(96)
        if lib.nvmlDeviceGetHandleByIndex_v2(index, ctypes.byref(handle)) != 0:
            continue
        if lib.nvmlDeviceGetMemoryInfo(handle, ctypes.byref(memory)) != 0:
            continue
        lib.nvmlDeviceGetName(handle, name, len(name))
        result.append({"name": name.value.decode(errors="replace"), "used": memory.used, "total": memory.total})
    return result


def snapshot() -> dict[str, Any]:
    """{cpu: {percent, cores}, ram: {used, total}, gpus: [{name, used, total}], disk: {used, total}}."""
    disk = shutil.disk_usage(MODELS_PATH) if os.path.isdir(MODELS_PATH) else None
    return {
        "cpu": {"percent": _cpu_percent(), "cores": os.cpu_count()},
        "ram": _memory(),
        "gpus": _gpus(),
        "disk": {"used": disk.used, "total": disk.total} if disk else None,
    }
