"""Process resource measurement (stdlib only).

- Peak RAM: OS-recorded process peaks (Windows PeakWorkingSetSize / PeakPagefileUsage;
  Linux/macOS ru_maxrss). These are process-lifetime peaks: run each benchmark in a
  fresh process for a clean value.
- CPU: process CPU time / wall time (100% = one core) and normalized by logical cores.
- VRAM / GPU shared memory: not measured in 0.1-alpha (reported as not measured, never 0).
"""

from __future__ import annotations

import os
import sys
import time


def _windows_mem() -> dict:
    import ctypes
    from ctypes import wintypes

    class PMC(ctypes.Structure):
        _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD),
                    ("PeakWorkingSetSize", ctypes.c_size_t), ("WorkingSetSize", ctypes.c_size_t),
                    ("QuotaPeakPagedPoolUsage", ctypes.c_size_t), ("QuotaPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaNonPagedPoolUsage", ctypes.c_size_t), ("PagefileUsage", ctypes.c_size_t),
                    ("PeakPagefileUsage", ctypes.c_size_t), ("PrivateUsage", ctypes.c_size_t)]

    c = PMC()
    c.cb = ctypes.sizeof(PMC)
    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    psapi = ctypes.WinDLL("psapi", use_last_error=True)
    k32.GetCurrentProcess.restype = wintypes.HANDLE
    psapi.GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.POINTER(PMC), wintypes.DWORD]
    psapi.GetProcessMemoryInfo.restype = wintypes.BOOL
    if not psapi.GetProcessMemoryInfo(k32.GetCurrentProcess(), ctypes.byref(c), c.cb):
        raise OSError(ctypes.get_last_error(), "GetProcessMemoryInfo failed")
    return {"peak_working_set_bytes": c.PeakWorkingSetSize, "working_set_bytes": c.WorkingSetSize,
            "peak_commit_bytes": c.PeakPagefileUsage, "private_bytes": c.PrivateUsage,
            "source": "GetProcessMemoryInfo"}


def memory_snapshot() -> dict:
    try:
        if sys.platform == "win32":
            return _windows_mem()
        import resource

        maxrss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        scale = 1 if sys.platform == "darwin" else 1024  # Linux reports KiB
        return {"peak_rss_bytes": maxrss * scale, "source": "getrusage"}
    except Exception as exc:  # measurement failure must be visible, not zero
        return {"error": repr(exc)}


def gpu_memory() -> dict:
    return {"measured": False, "dedicated_peak_bytes": None, "shared_peak_bytes": None,
            "reason": "per-process GPU counters not integrated in 0.1-alpha (NOT VERIFIED)"}


class Meter:
    """with Meter() as m: ...  -> m.result: wall, cpu, cpu%, memory peaks."""

    def __enter__(self) -> "Meter":
        self._w0 = time.perf_counter()
        self._c0 = time.process_time()
        return self

    def __exit__(self, *exc) -> None:
        wall = time.perf_counter() - self._w0
        cpu = time.process_time() - self._c0
        ncpu = os.cpu_count() or 1
        self.result = {"wall_s": wall, "cpu_s": cpu,
                       "cpu_percent_one_core": 100 * cpu / wall if wall > 0 else None,
                       "cpu_percent_all_cores": 100 * cpu / wall / ncpu if wall > 0 else None,
                       "logical_cpus": ncpu, "memory": memory_snapshot(), "gpu": gpu_memory()}
