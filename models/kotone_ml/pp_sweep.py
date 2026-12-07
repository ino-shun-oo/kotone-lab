"""ML-0007：vad_tiny の区間化パラメータ（threshold / min_speech / min_silence / pad）を synth_vad dev で探索する。

区間化は SE の kotone.vad.probs_to_segments、採点は QA の kotone_bench.metrics.event_prf1（collar 0.2 s、`vad` ラベル）。

    PYTHONPATH="models;src;benchmarks" .venv/Scripts/python -m kotone_ml.pp_sweep dev            # 探索
    PYTHONPATH="models;src;benchmarks" .venv/Scripts/python -m kotone_ml.pp_sweep test 0.5 0.15 0.2 0.05  # 単一設定の評価

test は選択に使わず、選んだ設定と既定値の確認にだけ使う。
"""
import itertools, json, sys
import numpy as np, soundfile as sf, onnxruntime as ort
from kotone_ml import KOTONE_ROOT
from kotone_ml.features import log_mel_np
from kotone.vad import probs_to_segments
from kotone_bench.metrics import event_prf1, frame_prf1
import os
MODEL = os.environ.get("KOTONE_VAD_MODEL", "vad_tiny")  # 例: KOTONE_VAD_MODEL=vad_tiny_v2
split = sys.argv[1]
rows = [json.loads(l) for l in open(f"datasets/synth_vad/processed/manifests/{split}.jsonl", encoding="utf-8")]
s = ort.InferenceSession(f"models/{MODEL}/model.onnx", providers=["CPUExecutionProvider"])
P = []
for r in rows:
    x, sr = sf.read(KOTONE_ROOT / r["audio"], dtype="float32"); assert sr == 16000
    P.append(s.run(None, {"features": log_mel_np(x)[None].astype(np.float32)})[0][0])
def score(th, ms, sil, pad):
    tp = fp = fn = 0; fr = []
    for r, p in zip(rows, P):
        hyp = [(a.start, a.end) if hasattr(a, "start") else tuple(a) for a in
               probs_to_segments(p, threshold=th, min_speech=ms, min_silence=sil, pad=pad, total=r["duration"])]
        e = event_prf1([tuple(v) for v in r["vad"]], hyp)
        tp += e["tp"]; fp += e["fp"]; fn += e["fn"]
        f = frame_prf1([tuple(v) for v in r["vad"]], hyp, r["duration"])["f1"]; fr.append(f if f is not None else np.nan)
    pr = tp / max(tp + fp, 1); rc = tp / max(tp + fn, 1)
    return {"event_f1": 2*pr*rc/max(pr+rc,1e-9), "event_p": pr, "event_r": rc, "frame_f1_mean": float(np.nanmean(fr))}
if len(sys.argv) > 2:
    th, ms, sil, pad = map(float, sys.argv[2:6]); print(json.dumps({"model": MODEL, "split": split, "params": [th, ms, sil, pad], **score(th, ms, sil, pad)})); sys.exit()
res = []
GRIDS = [  # 3 回に分けて広げた探索範囲の和集合
    ([0.4, 0.5, 0.6, 0.7, 0.8], [0.0, 0.05, 0.1, 0.15, 0.25], [0.05, 0.1, 0.15, 0.2, 0.3], [0.0, 0.02, 0.05, 0.1]),
    ([0.75, 0.85, 0.9, 0.95], [0.0, 0.05, 0.1], [0.15, 0.2, 0.25], [0.0, 0.02, 0.05]),
]
seen = set()
for th, ms, sil, pad in (c for g in GRIDS for c in itertools.product(*g)):
    if (th, ms, sil, pad) in seen:
        continue
    seen.add((th, ms, sil, pad))
    res.append({"params": [th, ms, sil, pad], **score(th, ms, sil, pad)})
res.sort(key=lambda d: -d["event_f1"])
default = next((d for d in res if d["params"] == [0.5, 0.15, 0.2, 0.05]), None)
print("default", default)
for d in res[:8]: print(d)
import hashlib
best05 = next(d for d in res if d["params"][0] == 0.5)
out = {"model": MODEL, "split": split, "onnx_sha256": hashlib.sha256((KOTONE_ROOT / f"models/{MODEL}/model.onnx").read_bytes()).hexdigest(),
       "default": default, "best_threshold_0.5": best05, "n_configs": len(res), "all": res}
d = KOTONE_ROOT / "experiments/ml/ML-0007-vad-postprocess"; d.mkdir(parents=True, exist_ok=True)
(d / f"sweep_{split}_{MODEL}.json").write_text(json.dumps(out, indent=1), encoding="utf-8", newline="\n")
print("best at threshold 0.5:", best05)
