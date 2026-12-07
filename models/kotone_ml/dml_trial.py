"""GPU 学習の試行（ML-0006）：DirectML（torch-directml）で TinyVAD / PhonemeCTC の学習ステップが動くかと速度。

torch-directml は Python 3.13 用が無いため、別の Python 3.12 環境（.tmp/ml/dml-venv、Git 管理外）で実行する:

    PYTHONPATH=models .tmp/ml/dml-venv/Scripts/python -m kotone_ml.dml_trial --exp ML-0006-dml-trial

同じ torch（2.4.1+cpu）の CPU と比較する。入力は bench.py と同じ固定長ダミー（batch 32 × 4 秒）。
pack_padded は使わない（lengths=None）。CTC 損失が DirectML で失敗したら CPU で計算して記録する。
他の学習・ベンチマークと同時に実行しないこと。
"""

from __future__ import annotations

import argparse
import json
import platform
import sys
import time
import traceback

import numpy as np
import torch

from . import KOTONE_ROOT, vocab
from .nets import PhonemeCTC, TinyVAD


def step_times(task: str, dev, steps: int, batch: int = 32, T: int = 401) -> dict:
    torch.manual_seed(0)
    m = (PhonemeCTC(len(vocab.SYMBOLS)) if task == "ctc" else TinyVAD()).to(dev)
    opt = torch.optim.AdamW(m.parameters(), 1e-3)
    x = (torch.randn(batch, T, 80) - 5).to(dev)
    out = {"device": str(dev), "loss_on": str(dev)}
    if task == "ctc":
        ys = torch.randint(2, len(vocab.SYMBOLS), (batch * 30,))
        il = PhonemeCTC.out_lengths(torch.full((batch,), T))
        tl = torch.full((batch,), 30)
        ctc = torch.nn.CTCLoss(zero_infinity=True)
    else:
        target = torch.rand(batch, T).round().to(dev)
    ts, losses = [], []
    for i in range(steps + 2):
        t = time.perf_counter()
        lg = m.logits(x)
        if task == "ctc":
            lp = torch.log_softmax(lg, -1).transpose(0, 1)
            try:
                loss = ctc(lp, ys.to(lp.device), il.to(lp.device), tl.to(lp.device))
            except Exception as e:  # DirectML に CTC が無い場合は CPU で計算（勾配は転送される）
                out["loss_on"] = "cpu (fallback)"
                out.setdefault("ctc_error", f"{type(e).__name__}: {str(e)[:200]}")
                loss = ctc(lp.cpu(), ys, il, tl)
        else:
            loss = torch.nn.functional.binary_cross_entropy_with_logits(lg, target)
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(float(loss.item()))  # item() で同期させてから時間を測る
        if i >= 2:
            ts.append(time.perf_counter() - t)
    med = float(np.median(ts))
    out.update({"median_s_per_step": med, "p90_s": float(np.percentile(ts, 90)),
                "audio_s_per_s": batch * (T - 1) / 100 / med, "first_losses": losses[:4], "last_loss": losses[-1]})
    return out


def forward_parity(task: str, dev) -> float:
    torch.manual_seed(1)
    m = (PhonemeCTC(len(vocab.SYMBOLS)) if task == "ctc" else TinyVAD()).eval()
    x = torch.randn(2, 301, 80) - 5
    with torch.no_grad():
        a = m.logits(x)
        b = m.to(dev).logits(x.to(dev)).cpu()
    return float((a - b).abs().max())


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", default="ML-0006-dml-trial")
    ap.add_argument("--steps", type=int, default=6)
    ap.add_argument("--threads", type=int, default=6)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    import torch_directml

    dml = torch_directml.device()
    res = {"experiment": a.exp, "note": "dummy fixed-size inputs (batch 32 x 4 s); no pack_padded; same torch build for CPU and DirectML",
           "env": {"python": platform.python_version(), "torch": torch.__version__,
                   "torch_directml": getattr(torch_directml, "__version__", "unknown"),
                   "dml_device": torch_directml.device_name(0).rstrip("\x00"), "cpu_threads": a.threads},
           "results": {}}
    for task in ("vad", "ctc"):
        r = {}
        for name, dev in (("cpu", torch.device("cpu")), ("dml", dml)):
            try:
                r[name] = step_times(task, dev, a.steps)
            except Exception as e:
                r[name] = {"error": f"{type(e).__name__}: {str(e)[:300]}", "trace": traceback.format_exc()[-800:]}
            print(task, name, {k: v for k, v in r[name].items() if k != "trace"}, flush=True)
        try:
            r["forward_max_abs_diff_cpu_vs_dml"] = forward_parity(task, dml)
        except Exception as e:
            r["forward_max_abs_diff_cpu_vs_dml"] = f"error: {type(e).__name__}: {str(e)[:200]}"
        res["results"][task] = r
    d = KOTONE_ROOT / "experiments" / "ml" / a.exp
    d.mkdir(parents=True, exist_ok=True)
    (d / "result.json").write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8", newline="\n")
    print(json.dumps({t: {k: (v if not isinstance(v, dict) else {kk: vv for kk, vv in v.items() if kk != "trace"})
                          for k, v in r.items()} for t, r in res["results"].items()}, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
