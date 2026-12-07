"""Load models under test from "module:attr" specs.

Accepted VAD targets (matches SE's provisional API `kotone.vad.detect(x, sr)`):
  - a callable `detect(samples, sr) -> [(start_s, end_s), ...]`
  - a class / object with `.detect(samples, sr)`; optional streaming `reset/process/flush`.

Mock exclusion: objects or results with `is_mock = True` are flagged and must not be used
for performance claims (the benchmark marks the record NOT VERIFIED).
"""

from __future__ import annotations

import importlib
import inspect
from typing import Any


def load(spec: str) -> Any:
    if ":" not in spec:
        raise ValueError(f"spec must be 'module:attr', got {spec!r}")
    mod_name, attr = spec.split(":", 1)
    obj: Any = importlib.import_module(mod_name)
    for part in attr.split("."):
        obj = getattr(obj, part)
    return obj


def parse_kwargs(items: list[str] | None) -> dict:
    """["model=vad_tiny", "threshold=0.5"] -> {"model": "vad_tiny", "threshold": 0.5}"""
    out = {}
    for it in items or []:
        k, _, v = it.partition("=")
        for conv in (int, float):
            try:
                v = conv(v)
                break
            except ValueError:
                pass
        out[k] = v
    return out


def _probe_mock(fn, kwargs: dict) -> bool:
    mod = inspect.getmodule(fn)
    mock = bool(getattr(fn, "is_mock", False) or getattr(mod, "IS_MOCK", False))
    backend = getattr(mod, "get_backend", None)  # e.g. kotone.vad.get_backend(model)
    if callable(backend):
        try:
            be = backend(kwargs["model"]) if "model" in kwargs else backend()
            mock = mock or bool(getattr(be, "is_mock", False))
        except Exception:
            pass
    return mock


class FunctionVAD:
    def __init__(self, fn, name: str, kwargs: dict | None = None):
        self.fn = fn
        self.kwargs = kwargs or {}
        self.name = name + (f" {self.kwargs}" if self.kwargs else "")
        self.is_mock = _probe_mock(fn, self.kwargs)

    def detect(self, samples, sr):
        r = self.fn(samples, sr, **self.kwargs)
        if getattr(r, "is_mock", False):  # result-level flag (e.g. kotone Segments.is_mock)
            self.is_mock = True
        return r


class FunctionASR:
    """Wraps `transcribe(x, sr, **kw) -> result(.text, .phonemes, .is_mock)` (SE's kotone.asr API)."""

    def __init__(self, fn, name: str, kwargs: dict | None = None):
        self.fn = fn
        self.kwargs = kwargs or {}
        self.name = name + (f" {self.kwargs}" if self.kwargs else "")
        self.is_mock = _probe_mock(fn, self.kwargs)

    def transcribe(self, samples, sr) -> dict:
        r = self.fn(samples, sr, **self.kwargs)
        if isinstance(r, str):
            return {"text": r, "phonemes": None, "is_mock": self.is_mock}
        get = (lambda k: r.get(k)) if isinstance(r, dict) else (lambda k: getattr(r, k, None))
        ph = get("phonemes")
        return {"text": get("text") or "", "phonemes": " ".join(ph) if isinstance(ph, (list, tuple)) else ph,
                "is_mock": bool(get("is_mock")) or self.is_mock}


def load_asr(spec: str, kwargs: dict | None = None) -> FunctionASR:
    obj = load(spec)
    if inspect.isclass(obj):
        inst = obj(**(kwargs or {}))
        return FunctionASR(lambda x, sr: inst.transcribe(x, sr), spec)
    return FunctionASR(obj, spec, kwargs)


def to_segments(raw) -> list[tuple[float, float]]:
    """Accept [(s, e)], [[s, e, ...]], objects with .start/.end, or dicts with start/end."""
    out = []
    for s in raw or []:
        if isinstance(s, dict):
            out.append((float(s["start"]), float(s["end"])))
        elif hasattr(s, "start") and hasattr(s, "end"):
            out.append((float(s.start), float(s.end)))
        else:
            out.append((float(s[0]), float(s[1])))
    return out


def load_vad(spec: str, kwargs: dict | None = None) -> Any:
    obj = load(spec)
    if inspect.isclass(obj):
        obj = obj(**(kwargs or {}))
    if hasattr(obj, "detect"):
        if not hasattr(obj, "name"):
            try:
                obj.name = spec
            except AttributeError:
                pass
        return obj
    if callable(obj):
        return FunctionVAD(obj, spec, kwargs)
    raise TypeError(f"{spec} is neither a detect() callable nor an object with .detect()")


def prepare_input(samples, model: Any):
    """Hand external models a numpy float32 array (SE's API expects np.ndarray or a path).
    QA's own stdlib baselines keep array('f'). Conversion happens outside timed regions."""
    if type(model).__module__.startswith("kotone_bench.baselines"):
        return samples
    try:
        import numpy as np
    except ImportError:
        return samples
    return np.frombuffer(samples, dtype=np.float32) if hasattr(samples, "typecode") else np.asarray(
        samples, dtype=np.float32)


def supports_streaming(model: Any) -> bool:
    return all(callable(getattr(model, m, None)) for m in ("reset", "process", "flush"))


def is_mock(model: Any) -> bool:
    return bool(getattr(model, "is_mock", False))
