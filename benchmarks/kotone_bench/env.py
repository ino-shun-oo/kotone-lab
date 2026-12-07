"""Execution environment capture for experiment records (read-only; never changes Git state)."""

from __future__ import annotations

import importlib.metadata
import importlib.util
import os
import platform
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

THREAD_VARS = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS")


def _git(args: list[str], cwd: Path) -> str | None:
    try:
        r = subprocess.run(["git", *args], cwd=cwd, capture_output=True, text=True, timeout=10)
        return r.stdout.strip() if r.returncode == 0 else None
    except (OSError, subprocess.SubprocessError):
        return None


def repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def runtime_info() -> dict:
    """Which `kotone` runtime is measured: version and, when it is a git checkout, its commit.
    Located without importing it. Needed once the runtime lives in its own repository."""
    try:
        spec = importlib.util.find_spec("kotone")
    except (ImportError, ValueError):
        spec = None
    if spec is None or not spec.origin:
        return {"kotone": None}
    pkg = Path(spec.origin).resolve().parent
    try:
        version = importlib.metadata.version("kotone")
    except importlib.metadata.PackageNotFoundError:
        version = None
    status = _git(["status", "--porcelain", "--", "."], pkg)
    return {"kotone": {"version": version, "git_commit": _git(["rev-parse", "HEAD"], pkg),
                       "git_dirty": None if status is None else bool(status)}}


def capture() -> dict:
    root = repo_root()
    status = _git(["status", "--porcelain"], root)
    qa_status = _git(["status", "--porcelain", "--", "benchmarks", "tests"], root)
    return {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "git": {"commit": _git(["rev-parse", "HEAD"], root),
                "dirty": None if status is None else bool(status),
                # parallel departments keep the repo dirty; the measuring code itself must be clean
                "bench_code_dirty": None if qa_status is None else bool(qa_status)},
        "python": sys.version.split()[0],
        "implementation": platform.python_implementation(),
        "os": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor(),
        "logical_cpus": os.cpu_count(),
        "thread_env": {k: os.environ.get(k) for k in THREAD_VARS},
        "runtime": runtime_info(),
    }
