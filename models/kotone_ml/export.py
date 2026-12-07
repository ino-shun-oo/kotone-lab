"""学習済み重み → ONNX + kotone_model.json（SE ランタイム契約）。PyTorch と ONNX Runtime の出力一致を確認する。

    python -m kotone_ml.export vad_tiny phoneme_ctc

契約：VAD  features[1,T,80] → prob[1,T]；ASR features[1,T,80] → log_probs[1,T',V]（CTC, blank=0）。
"""

from __future__ import annotations

import argparse
import json
import sys
import time

import numpy as np
import torch

from . import KOTONE_ROOT, vocab
from .features import FLOOR, F_MAX, F_MIN, HOP, N_FFT, N_MELS, SR, WIN
from .nets import PhonemeCTC, TinyVAD, n_params

FEATURES = {"sample_rate": SR, "n_fft": N_FFT, "win_length": WIN, "hop_length": HOP, "n_mels": N_MELS,
            "f_min": F_MIN, "f_max": F_MAX, "log_floor": FLOOR, "mel": "htk", "window": "hann_periodic", "center": True}


VOCAB: dict[str, list] = {}


def load(name: str):
    ck = torch.load(KOTONE_ROOT / "models" / name / "weights" / "model.pt", map_location="cpu")
    m = TinyVAD() if ck["task"] == "vad" else PhonemeCTC(len(ck["vocab"]))
    m.load_state_dict(ck["state_dict"])
    VOCAB[name] = ck["vocab"]
    return ck["task"], m.eval()


# 現在の重みの学習経緯（再学習したら更新する）
PROVENANCE = {
    "vad_tiny": "Kotone ML; synthetic TTS (ML-0001), DE synth_vad fine-tune (ML-0005), then final synth_vad ed6d028 (ML-0008); see experiments/ml",
    "phoneme_ctc": "Kotone ML; synthetic TTS (ML-0002), FLEURS ja train fine-tune (ML-0004), then longer FLEURS training with speed perturbation (ML-0009); see experiments/ml",
}

# VAD の区間化設定（SE の kotone.vad が読む）。現行の重みに対して synth_vad dev で選んだ値（ML-0007）。重みを替えたら選び直す。
VAD_SEGMENTATION = {
    "vad_tiny": {"threshold": 0.8, "postprocess": {"min_speech_ms": 150, "min_silence_ms": 200, "pad_ms": 50}},
}


def export(name: str, opset: int = 18) -> dict:
    task, m = load(name)
    out_name = "prob" if task == "vad" else "log_probs"
    d = KOTONE_ROOT / "models" / name
    path = d / "model.onnx"
    x = torch.randn(1, 300, N_MELS) - 5
    T = torch.export.Dim("T", min=8, max=100000)
    torch.onnx.export(m, (x,), str(path), input_names=["features"], output_names=[out_name], opset_version=opset,
                      dynamo=True, external_data=False, dynamic_shapes=({1: T},))
    meta = {"task": "vad" if task == "vad" else "asr", "input": "features", "output": out_name, "features": FEATURES,
            "frame_shift_ms": 10 if task == "vad" else 20, "params": n_params(m),
            "provenance": PROVENANCE.get(name, "Kotone ML (see experiments/ml)"), "status": "0.1-alpha prototype"}
    if task == "vad":
        seg = VAD_SEGMENTATION.get(name, {"threshold": 0.5})
        meta.update({**seg, "causal": True})
    else:
        meta.update({"vocab": list(VOCAB[name]), "blank": 0, "decoder": "ctc_greedy", "output_length": "(T-1)//2+1"})
    (d / "kotone_model.json").write_text(json.dumps(meta, indent=1, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
    return {"name": name, "onnx_bytes": path.stat().st_size, **verify(name, m, out_name)}


def verify(name: str, m, out_name: str) -> dict:
    import onnxruntime as ort

    so = ort.SessionOptions()
    so.intra_op_num_threads = 1
    s = ort.InferenceSession(str(KOTONE_ROOT / "models" / name / "model.onnx"), so, providers=["CPUExecutionProvider"])
    diffs = {}
    rng = np.random.default_rng(0)
    for T in (37, 101, 1000):
        x = (rng.standard_normal((1, T, N_MELS)) * 3 - 8).astype(np.float32)
        with torch.no_grad():
            ref = m(torch.from_numpy(x)).numpy()
        got = s.run([out_name], {"features": x})[0]
        assert got.shape == ref.shape, (got.shape, ref.shape)
        diffs[T] = float(np.abs(got - ref).max())
    # 10 秒音声（1001 フレーム）の推論時間と RTF（1 スレッド）
    x = (rng.standard_normal((1, 1001, N_MELS)) - 8).astype(np.float32)
    s.run(None, {"features": x})
    ts = []
    for _ in range(10):
        t = time.perf_counter()
        s.run(None, {"features": x})
        ts.append(time.perf_counter() - t)
    med = float(np.median(ts))
    return {"max_abs_diff_by_T": diffs, "ort_1thread_10s_median_ms": med * 1000, "rtf_1thread": med / 10.0}


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("names", nargs="+")
    for n in ap.parse_args().names:
        print(json.dumps(export(n), indent=1))


if __name__ == "__main__":
    main()
