"""実験記録用の環境情報とメモリ計測（Windows は ctypes、他 OS は resource）。"""

from __future__ import annotations

import os
import platform
import sys


def peak_rss_mb() -> float:
    if os.name == "nt":
        import ctypes
        from ctypes import wintypes

        class PMC(ctypes.Structure):
            _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD),
                        ("PeakWorkingSetSize", ctypes.c_size_t), ("WorkingSetSize", ctypes.c_size_t),
                        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t), ("QuotaPagedPoolUsage", ctypes.c_size_t),
                        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t), ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                        ("PagefileUsage", ctypes.c_size_t), ("PeakPagefileUsage", ctypes.c_size_t)]

        c = PMC()
        c.cb = ctypes.sizeof(PMC)
        k32 = ctypes.WinDLL("kernel32")
        psapi = ctypes.WinDLL("psapi")
        k32.GetCurrentProcess.restype = wintypes.HANDLE
        psapi.GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.POINTER(PMC), wintypes.DWORD]
        psapi.GetProcessMemoryInfo(k32.GetCurrentProcess(), ctypes.byref(c), c.cb)
        return c.PeakWorkingSetSize / 2**20
    import resource

    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024


def env_info() -> dict:
    import numpy
    import torch

    info = {"python": sys.version.split()[0], "platform": platform.platform(), "processor": platform.processor(),
            "torch": torch.__version__, "numpy": numpy.__version__, "torch_threads": torch.get_num_threads()}
    try:
        import onnxruntime

        info["onnxruntime"] = onnxruntime.__version__
    except ImportError:
        pass
    return info


def git_info() -> dict:
    import subprocess

    from . import KOTONE_ROOT

    def run(*a):
        try:
            return subprocess.run(["git", *a], cwd=KOTONE_ROOT, capture_output=True, text=True, timeout=20).stdout.strip()
        except Exception:
            return None

    st = run("status", "--porcelain", "--", "models", "experiments/ml")
    return {"commit": run("rev-parse", "HEAD"), "dirty_models_experiments_ml": bool(st) if st is not None else None}


def data_fingerprint(data) -> dict:
    """再生成・照合用：マニフェスト（jsonl / stats.json）の SHA-256 と件数。"""
    import hashlib
    from pathlib import Path

    out = {}
    for f in sorted(Path(data).glob("*.jsonl")) + sorted(Path(data).glob("stats.json")):
        b = f.read_bytes()
        out[f.name] = {"sha256": hashlib.sha256(b).hexdigest(), "lines": b.count(b"\n")}
    return out
