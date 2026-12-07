"""Benchmark runners.

vad   : synthetic-corpus VAD benchmark (accuracy on synthetic ground truth + speed + memory)
asr   : score hypothesis JSONL against reference JSONL (CER / Kana CER / PER with bootstrap CI)
leak  : manifest leakage check

Every record carries label-source and verdict fields so that unverified results are not mistaken for verified ones.
Synthetic-data accuracy is pipeline verification only, never recognition performance.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

from . import __version__, adapters, env, leakage, metrics, resources, stats, synth
from .normalize import NORMALIZER_VERSION


def _record(kind: str, experiment_id: str | None, conditions: dict) -> dict:
    return {"experiment_id": experiment_id, "kind": kind, "tool": f"kotone_bench {__version__}",
            "department": "QA", "environment": env.capture(), "conditions": conditions,
            "verdict_qa": "NOT VERIFIED", "anomalies": []}


# --------------------------------------------------------------------------
# VAD
# --------------------------------------------------------------------------
def run_vad(model_spec: str = "kotone_bench.baselines:EnergyVAD", model_kwargs: dict | None = None, n_utts: int = 30, seed: int = 0,
            duration: float = 4.0, repeats: int = 3, warmup: int = 2, chunk_ms: int = 20,
            collar: float = 0.2, experiment_id: str | None = None) -> dict:
    model = adapters.load_vad(model_spec, model_kwargs)
    corpus = synth.make_corpus(n_utts, seed=seed, duration=duration)
    total_audio = sum(u.duration for u in corpus)
    rec = _record("vad-synthetic", experiment_id, {
        "model": model_spec, "model_kwargs": model_kwargs or {}, "model_name": getattr(model, "name", model_spec),
        "n_utts": n_utts,
        "seed": seed, "utt_duration_s": duration, "repeats": repeats, "warmup_utts": warmup,
        "chunk_ms": chunk_ms, "collar_s": collar, "sr": synth.SR, "data": "synthetic (not speech)"})

    inputs = [adapters.prepare_input(u.samples, model) for u in corpus]  # not timed
    for x, u in list(zip(inputs, corpus))[:warmup]:  # warmup, discarded
        model.detect(x, u.sr)

    with resources.Meter() as meter:
        rtfs, hyps = [], None
        for _ in range(repeats):
            t0 = time.perf_counter()
            out = [adapters.to_segments(model.detect(x, u.sr)) for x, u in zip(inputs, corpus)]
            rtfs.append(metrics.rtf(time.perf_counter() - t0, total_audio))
            hyps = hyps or out

    tp = fp = fn = 0
    ev_tp = ev_fp = ev_fn = 0
    ep = {"early_cut": 0, "late": 0, "miss": 0, "n": 0}
    offsets: list[float] = []
    for u, h in zip(corpus, hyps):
        f = metrics.frame_prf1(u.segments, h, u.duration)
        tp, fp, fn = tp + f["tp"], fp + f["fp"], fn + f["fn"]
        e = metrics.event_prf1(u.segments, h, collar)
        ev_tp, ev_fp, ev_fn = ev_tp + e["tp"], ev_fp + e["fp"], ev_fn + e["fn"]
        x = metrics.endpoint_errors(u.segments, h, collar)
        for k in ("early_cut", "late", "miss"):
            ep[k] += x[k]
        ep["n"] += x["n_utts"]
        offsets += x["end_offsets_s"]

    rec["results"] = {
        "label": "MEASURED",
        "accuracy_note": "synthetic ground truth: pipeline verification, not real-speech accuracy",
        "frame": metrics.prf1(tp, fp, fn),
        "event": metrics.prf1(ev_tp, ev_fp, ev_fn),
        "endpoint": {"early_cut_rate": ep["early_cut"] / ep["n"], "late_rate": ep["late"] / ep["n"],
                     "miss_rate": ep["miss"] / ep["n"], "n_utts": ep["n"],
                     "end_offset_s": stats.describe(offsets) if offsets else None},
        "rtf": stats.describe(rtfs),
        "resources": meter.result,
    }

    if adapters.supports_streaming(model):
        rec["results"]["streaming"] = _stream_vad(model, corpus, inputs, chunk_ms)
    else:
        rec["results"]["streaming"] = {"supported": False}

    if adapters.is_mock(model):
        rec["anomalies"].append("model is a mock: results excluded from performance evaluation")
    cv = rec["results"]["rtf"].get("cv")
    if cv is not None and cv > 0.10:
        rec["anomalies"].append(f"RTF CV {cv:.3f} > 0.10 (noisy timing)")
    return rec


def _stream_vad(model, corpus, inputs, chunk_ms: int) -> dict:
    sr = synth.SR
    step = int(sr * chunk_ms / 1000)
    lat: list[float] = []
    eou_delay: list[float] = []
    for u, x in zip(corpus, inputs):
        model.reset()
        emitted = []
        for i in range(0, len(x), step):
            chunk = x[i:i + step]
            t0 = time.perf_counter()
            segs = adapters.to_segments(model.process(chunk))
            dt = time.perf_counter() - t0
            lat.append(dt)
            audio_now = (i + len(chunk)) / sr
            for s in segs:
                emitted.append((s, audio_now + dt))
        for s in adapters.to_segments(model.flush()):
            emitted.append((s, u.duration))
        # EOU decision delay: when the segment covering a reference end was finalized
        for rs, re_ in u.segments:
            cands = [t for (hs, he), t in emitted if hs < re_ and he > rs]
            if cands:
                eou_delay.append(max(cands) - re_)
    return {"supported": True, "chunk_ms": chunk_ms,
            "chunk_compute_latency_s": metrics.latency_summary(lat),
            "chunk_rtf_p95": metrics.percentile(lat, 95) / (chunk_ms / 1000) if lat else None,
            "eou_decision_delay_s": metrics.latency_summary(eou_delay),
            "note": "audio fed faster than real time; delay = audio-clock emission time - reference end"}


# --------------------------------------------------------------------------
# ASR scoring
# --------------------------------------------------------------------------
PHONEME_FOLD = "lower+drop(pau,sil,sp)"
_PAUSES = {"pau", "sil", "sp", "<sil>", "|"}


def fold_phonemes(ph: str | list | None) -> str | None:
    """PER folding (recorded as PHONEME_FOLD): devoiced vowels (A I U E O) -> lower case, pauses dropped.
    Pauses are not phonemes; devoicing is an allophone, not a phoneme error."""
    if ph is None:
        return None
    toks = ph.split() if isinstance(ph, str) else list(ph)
    return " ".join(t.lower() for t in toks if t.lower() not in _PAUSES)


def score_asr(ref_path: str, hyp_path: str, experiment_id: str | None = None) -> dict:
    refs = {e["id"]: e for e in leakage.load_manifest(ref_path)}
    hyps = {e["id"]: e for e in leakage.load_manifest(hyp_path)}
    rec = _record("asr-score", experiment_id, {"ref": ref_path, "hyp": hyp_path,
                                               "normalizer": NORMALIZER_VERSION, "phoneme_fold": PHONEME_FOLD})
    return score_rows(refs, hyps, rec)


def score_rows(refs: dict, hyps: dict, rec: dict) -> dict:
    ids = sorted(refs)
    missing = [i for i in ids if i not in hyps]
    extra = [i for i in hyps if i not in refs]
    mock = sum(1 for e in hyps.values() if e.get("is_mock"))

    def field(e: dict, *names: str) -> str | None:
        for n in names:
            if e.get(n) is not None:
                return e[n]
        return None

    # missing hypothesis = all deletions; null reference labels are skipped (null = no label)
    t_ids = [i for i in ids if field(refs[i], "text") is not None]
    c = metrics.cer([refs[i]["text"] for i in t_ids], [field(hyps.get(i, {}), "text") or "" for i in t_ids])
    res = {"label": "MEASURED", "cer": c.to_dict(),
           "cer_ci95": stats.corpus_rate_ci(c.per_utt) if t_ids else None,
           "missing_hyp": len(missing), "extra_hyp": len(extra), "mock_hyp": mock}
    k_ids = [i for i in ids if field(refs[i], "kana") is not None]
    if k_ids and any(field(hyps.get(i, {}), "kana") is not None for i in k_ids):
        k = metrics.kana_cer([refs[i]["kana"] for i in k_ids], [field(hyps.get(i, {}), "kana") or "" for i in k_ids])
        res["kana_cer"] = k.to_dict()
    p_ids = [i for i in ids if field(refs[i], "phonemes", "phones") is not None]
    if p_ids and any(field(hyps.get(i, {}), "phonemes", "phones") is not None for i in p_ids):
        p = metrics.per([fold_phonemes(field(refs[i], "phonemes", "phones")) for i in p_ids],
                        [fold_phonemes(field(hyps.get(i, {}), "phonemes", "phones")) or "" for i in p_ids])
        res["per"] = p.to_dict()
        res["per_ci95"] = stats.corpus_rate_ci(p.per_utt)
    srcs = {json.dumps(refs[i].get("label_source"), sort_keys=True, ensure_ascii=False) for i in ids
            if refs[i].get("label_source")}
    res["reference_label_source"] = sorted(srcs)
    if any("auto:" in s for s in srcs):
        res["reference_note"] = "some reference labels are automatic (auto:), not gold"
    rec["results"] = {**rec.get("results", {}), **res}
    if missing:
        rec["anomalies"].append(f"{len(missing)} references without hypothesis (scored as deletions)")
    if mock:
        rec["anomalies"].append(f"{mock} mock hypotheses: excluded from performance claims")
    return rec


def run_asr(manifest: str, model_spec: str = "kotone.asr:transcribe", model_kwargs: dict | None = None,
            limit: int | None = None, experiment_id: str | None = None, hyp_out: str | Path | None = None) -> dict:
    """Run an ASR model over a manifest (timed), write hypothesis JSONL, and score it."""
    root = env.repo_root()
    rows = leakage.load_manifest(manifest)[:limit]
    model = adapters.load_asr(model_spec, model_kwargs)
    rec = _record("asr-run", experiment_id, {"model": model.name, "manifest": manifest,
                                             "manifest_sha256": leakage.sha256_file(manifest), "n_utts": len(rows),
                                             "normalizer": NORMALIZER_VERSION, "phoneme_fold": PHONEME_FOLD})
    hyps, per_utt_rtf = {}, []
    proc = audio = 0.0
    with resources.Meter() as meter:
        for e in rows:
            x, sr = synth.read_wav(root / e["audio"])
            x = adapters.prepare_input(x, model)
            t0 = time.perf_counter()
            r = model.transcribe(x, sr)
            dt = time.perf_counter() - t0
            dur = len(x) / sr
            proc, audio = proc + dt, audio + dur
            per_utt_rtf.append(dt / dur)
            hyps[e["id"]] = {"id": e["id"], "text": r["text"], "kana": r["text"], "phonemes": r["phonemes"],
                             "is_mock": r["is_mock"]}
    rec["results"] = {"label": "MEASURED", "rtf": metrics.rtf(proc, audio) if audio else None,
                      "rtf_per_utt": stats.describe(per_utt_rtf) if per_utt_rtf else None,
                      "audio_s": audio, "resources": meter.result,
                      "hyp_note": "model text is a kana reading: compare with kana_cer; cer vs kanji text is indicative only"}
    if hyp_out:
        Path(hyp_out).parent.mkdir(parents=True, exist_ok=True)
        Path(hyp_out).write_text("\n".join(json.dumps(h, ensure_ascii=False) for h in hyps.values()) + "\n",
                                 encoding="utf-8", newline="\n")
        rec["conditions"]["hyp_out"] = str(hyp_out)
    return score_rows({e["id"]: e for e in rows}, hyps, rec)


def run_vad_manifest(manifest: str, model_spec: str = "kotone_bench.baselines:EnergyVAD",
                     model_kwargs: dict | None = None, limit: int | None = None, collar: float = 0.2,
                     experiment_id: str | None = None, label_field: str = "vad") -> dict:
    """VAD accuracy + speed on a DE manifest whose rows carry `vad` (and optionally `eou`) labels."""
    root = env.repo_root()
    rows = [e for e in leakage.load_manifest(manifest) if e.get(label_field) is not None][:limit]
    model = adapters.load_vad(model_spec, model_kwargs)
    rec = _record("vad-manifest", experiment_id, {"model": model_spec, "model_kwargs": model_kwargs or {}, "manifest": manifest,
                                                  "manifest_sha256": leakage.sha256_file(manifest),
                                                  "n_utts": len(rows), "collar_s": collar,
                                                  "label_field": label_field})
    tp = fp = fn = etp = efp = efn = 0
    ep = {"early_cut": 0, "late": 0, "miss": 0, "n": 0}
    proc = audio = 0.0
    srcs = set()
    eou = {"n_eou": 0, "matched": 0, "miss": 0, "false_eou": 0, "delays": [], "clips": 0}
    with resources.Meter() as meter:
        for e in rows:
            x, sr = synth.read_wav(root / e["audio"])
            x = adapters.prepare_input(x, model)
            t0 = time.perf_counter()
            hyp = adapters.to_segments(model.detect(x, sr))
            proc += time.perf_counter() - t0
            dur = len(x) / sr
            audio += dur
            ref = [tuple(s) for s in e[label_field]]
            f = metrics.frame_prf1(ref, hyp, dur)
            tp, fp, fn = tp + f["tp"], fp + f["fp"], fn + f["fn"]
            v = metrics.event_prf1(ref, hyp, collar)
            etp, efp, efn = etp + v["tp"], efp + v["fp"], efn + v["fn"]
            d = metrics.endpoint_errors(ref, hyp, collar)
            for k in ("early_cut", "late", "miss"):
                ep[k] += d[k]
            ep["n"] += d["n_utts"]
            if e.get("eou"):
                q = metrics.eou_errors(e["eou"], hyp)
                for k in ("n_eou", "matched", "miss", "false_eou"):
                    eou[k] += q[k]
                eou["delays"] += q["delays_s"]
                eou["clips"] += 1
            srcs.add(json.dumps((e.get("label_source") or {}).get(label_field), ensure_ascii=False))
    n = ep["n"] or 1
    rec["results"] = {"label": "MEASURED", "frame": metrics.prf1(tp, fp, fn), "event": metrics.prf1(etp, efp, efn),
                      "endpoint": {"early_cut_rate": ep["early_cut"] / n, "late_rate": ep["late"] / n,
                                   "miss_rate": ep["miss"] / n, "n_utts": ep["n"]},
                      "rtf": metrics.rtf(proc, audio) if audio else None, "audio_s": audio,
                      "vad_label_source": sorted(srcs), "resources": meter.result}
    if eou["clips"]:
        n_e = eou["n_eou"] or 1
        rec["results"]["eou"] = {"clips": eou["clips"], "n_eou": eou["n_eou"], "miss_rate": eou["miss"] / n_e,
                                 "false_eou_per_clip": eou["false_eou"] / eou["clips"],
                                 "delay_s": metrics.latency_summary(eou["delays"]),
                                 "note": "offline segment ends vs placed EOU times (not streaming latency)"}
    if any("auto" in s or s == "null" for s in srcs):
        rec["anomalies"].append("VAD reference labels are automatic or unspecified, not gold: F1 is agreement, not accuracy")
    if adapters.is_mock(model):
        rec["anomalies"].append("model is a mock: results excluded from performance evaluation")
    return rec


def write_json(rec: dict, out: str | Path) -> Path:
    p = Path(out)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(rec, ensure_ascii=False, indent=2, default=str) + "\n", encoding="utf-8", newline="\n")
    return p


def summarize_vad(rec: dict) -> str:
    r = rec["results"]
    lines = [f"model: {rec['conditions']['model_name']}",
             f"frame F1 {r['frame']['f1']:.3f} (P {r['frame']['precision']:.3f} R {r['frame']['recall']:.3f})",
             f"event F1 {r['event']['f1']:.3f} @collar {rec['conditions']['collar_s']}s",
             f"early-cut {r['endpoint']['early_cut_rate']:.3f}  late {r['endpoint']['late_rate']:.3f}  "
             f"miss {r['endpoint']['miss_rate']:.3f}",
             f"RTF median {r['rtf']['median']:.4f} (CV {r['rtf']['cv']:.3f}, n={r['rtf']['n']})"]
    s = r.get("streaming", {})
    if s.get("supported"):
        cl = s["chunk_compute_latency_s"]
        lines.append(f"chunk latency p50 {cl['p50'] * 1e3:.3f} ms p95 {cl['p95'] * 1e3:.3f} ms "
                     f"p99 {'%.3f ms' % (cl['p99'] * 1e3) if cl['p99'] is not None else 'n/a'} (n={cl['n']})")
        ed = s["eou_decision_delay_s"]
        if ed["n"]:
            lines.append(f"EOU decision delay p50 {ed['p50']:.3f}s p95 {ed['p95']:.3f}s (n={ed['n']})")
    mem = r["resources"]["memory"]
    pk = mem.get("peak_working_set_bytes") or mem.get("peak_rss_bytes")
    if pk:
        lines.append(f"peak RAM {pk / 2**20:.1f} MiB (process lifetime)")
    lines += [f"anomaly: {a}" for a in rec["anomalies"]]
    return "\n".join(lines)

