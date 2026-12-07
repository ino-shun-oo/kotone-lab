"""CPU 性能測定（ML-0003）：学習ステップ時間のスレッド数依存と、ONNX Runtime 推論の RTF。

    python -m kotone_ml.bench --exp ML-0003-cpu-bench

入力は固定長のダミー特徴量（音声 4 秒 × バッチ 32 相当）なので、データ読み込み・特徴抽出は含まない。
他の学習・ベンチマークと同時に実行しないこと。
"""

from __future__ import annotations

import argparse
import json
import sys
import time

import numpy as np
import torch

from . import KOTONE_ROOT, vocab
from .nets import PhonemeCTC, TinyVAD, n_params
from .sysinfo import env_info, peak_rss_mb


def train_step_time(model_fn, threads: int, batch: int = 32, T: int = 401, steps: int = 6, task: str = "ctc") -> dict:
    torch.set_num_threads(threads)
    torch.manual_seed(0)
    m = model_fn()
    opt = torch.optim.AdamW(m.parameters(), 1e-3)
    x = torch.randn(batch, T, 80) - 5
    lens = torch.full((batch,), T)
    ys = torch.randint(2, len(vocab.SYMBOLS), (batch * 30,))
    ctc = torch.nn.CTCLoss(zero_infinity=True)
    ts = []
    for i in range(steps + 2):
        t = time.perf_counter()
        lg = m.logits(x, lens)
        if task == "ctc":
            loss = ctc(torch.log_softmax(lg, -1).transpose(0, 1), ys, m.out_lengths(lens), torch.full((batch,), 30))
        else:
            loss = torch.nn.functional.binary_cross_entropy_with_logits(lg, torch.rand_like(lg).round())
        opt.zero_grad()
        loss.backward()
        opt.step()
        if i >= 2:  # ウォームアップ除外
            ts.append(time.perf_counter() - t)
    med = float(np.median(ts))
    audio_s = batch * (T - 1) / 100
    return {"threads": threads, "median_s_per_step": med, "p90_s": float(np.percentile(ts, 90)), "audio_s_per_s": audio_s / med}


def ort_rtf(path, threads: int, seconds: float = 10.0, reps: int = 20) -> dict:
    import onnxruntime as ort

    so = ort.SessionOptions()
    so.intra_op_num_threads = threads
    so.inter_op_num_threads = 1
    s = ort.InferenceSession(str(path), so, providers=["CPUExecutionProvider"])
    x = (np.random.default_rng(0).standard_normal((1, int(seconds * 100) + 1, 80)) - 8).astype(np.float32)
    for _ in range(3):
        s.run(None, {"features": x})
    ts = []
    for _ in range(reps):
        t = time.perf_counter()
        s.run(None, {"features": x})
        ts.append(time.perf_counter() - t)
    med = float(np.median(ts))
    return {"threads": threads, "audio_s": seconds, "median_ms": med * 1000, "p90_ms": float(np.percentile(ts, 90)) * 1000, "rtf": med / seconds}


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", default="ML-0003-cpu-bench")
    ap.add_argument("--threads", nargs="+", type=int, default=[1, 2, 4, 6, 12])
    a = ap.parse_args()
    res = {"experiment": a.exp, "note": "dummy fixed-size inputs; excludes data loading and feature extraction",
           "train_ctc": {"params": n_params(PhonemeCTC(len(vocab.SYMBOLS))), "batch": 32, "audio_per_item_s": 4.0, "runs": []},
           "train_vad": {"params": n_params(TinyVAD()), "batch": 32, "audio_per_item_s": 4.0, "runs": []},
           "ort_inference": {}}
    for th in a.threads:
        r = train_step_time(lambda: PhonemeCTC(len(vocab.SYMBOLS)), th)
        res["train_ctc"]["runs"].append(r)
        print("ctc", r, flush=True)
        r = train_step_time(TinyVAD, th, task="vad")
        res["train_vad"]["runs"].append(r)
        print("vad", r, flush=True)
    for name in ("vad_tiny", "phoneme_ctc"):
        p = KOTONE_ROOT / "models" / name / "model.onnx"
        if p.exists():
            res["ort_inference"][name] = [ort_rtf(p, th) for th in (1, 2, 4)]
            print(name, res["ort_inference"][name], flush=True)
    res["peak_rss_mb"] = peak_rss_mb()
    res["env"] = env_info()
    d = KOTONE_ROOT / "experiments" / "ml" / a.exp
    d.mkdir(parents=True, exist_ok=True)
    (d / "result.json").write_text(json.dumps(res, indent=1) + "\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
