"""学習 CLI（CPU）。合成データ（kotone_ml.synth の出力）で VAD / 音素 CTC を学習する。

    python -m kotone_ml.train ctc --data .tmp/ml/synth_v1 --exp ML-0002 --minutes 20
    python -m kotone_ml.train vad --data .tmp/ml/synth_v1 --exp ML-0001 --minutes 6

出力：models/<name>/weights/model.pt（Git 管理外）、experiments/ml/<exp>/result.json（管理対象）。
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch

from . import KOTONE_ROOT, vocab
from .features import HOP, LogMel, n_frames
from .metrics import frame_prf, per
from .nets import PhonemeCTC, TinyVAD, n_params
from .data import open_set
from .synth import SynthSet, mix_snr, noise, vad_labels
from .sysinfo import data_fingerprint, env_info, git_info, peak_rss_mb

LM = LogMel()


def batch_feats(wavs: list[np.ndarray]) -> tuple[torch.Tensor, torch.Tensor]:
    n = max(len(w) for w in wavs)
    x = torch.zeros(len(wavs), n)
    for i, w in enumerate(wavs):
        x[i, : len(w)] = torch.from_numpy(w)
    with torch.no_grad():
        f = LM(x)
    lens = torch.tensor([n_frames(len(w)) for w in wavs])
    for i, l in enumerate(lens):  # パディング部分は無音相当の値に
        f[i, l:] = math.log(1e-10)
    return f, lens


def spec_augment(f: torch.Tensor, lens: torch.Tensor, rng: np.random.Generator) -> torch.Tensor:
    f = f.clone()
    floor = f.min()
    for i in range(f.shape[0]):
        for _ in range(2):
            w = int(rng.integers(0, 11))
            s = int(rng.integers(0, 80 - w))
            f[i, :, s: s + w] = floor
        for _ in range(2):
            w = int(rng.integers(0, min(25, max(1, int(lens[i]) // 8))))
            s = int(rng.integers(0, max(1, int(lens[i]) - w)))
            f[i, s: s + w, :] = floor
    return f


def speed_perturb(x: np.ndarray, factor: float) -> np.ndarray:
    """再生速度を factor 倍にする（線形補間の再標本化）。声の高さも同じ比率で変わる（factor<1 で低く・遅く）。"""
    n = max(int(round(len(x) / factor)), 1)
    return np.interp(np.arange(n) * factor, np.arange(len(x)), x).astype(np.float32)


def augment_wav(x: np.ndarray, rng: np.random.Generator, p_noise: float = 0.6, p_speed: float = 0.0,
                speed_range: tuple[float, float] = (0.85, 1.15)) -> np.ndarray:
    if p_speed > 0 and rng.random() < p_speed:  # 話者（声の高さ・話速）の偏りを補う
        x = speed_perturb(x, float(rng.uniform(*speed_range)))
    ref = float(np.sqrt(np.mean(x**2)) + 1e-9)
    if rng.random() < p_noise:
        x = mix_snr(x, noise(len(x), rng), float(rng.uniform(5, 35)), ref)
    x = x * 10 ** (rng.uniform(-25, 3) / 20) / max(ref * 10, 1e-3)  # 音量のばらつき
    return np.clip(x, -1, 1).astype(np.float32)


def fit_cmvn(model, ds, rng, k: int = 300):
    fs = [batch_feats([augment_wav(ds.wav(int(i)), rng)])[0][0] for i in rng.choice(len(ds), min(k, len(ds)), replace=False)]
    f = torch.cat(fs)
    model.cmvn.mean.copy_(f.mean(0))
    model.cmvn.std.copy_(f.std(0).clamp(min=1e-3))


# ---------------- CTC ----------------

def ctc_eval(model, ds, seed: int, noisy: bool) -> dict:
    rng = np.random.default_rng(seed)
    model.eval()
    refs, hyps = [], []
    with torch.no_grad():
        for i in range(len(ds)):
            w = ds.wav(i)
            w = augment_wav(w, rng, p_noise=1.0 if noisy else 0.0)
            f, _ = batch_feats([w])
            lp = model(f)[0].numpy()
            hyps.append(vocab.decode(vocab.ctc_greedy(lp)))
            refs.append(ds.rows[i]["phonemes"].split())
    res = {"per": per(refs, hyps), "per_merge_devoiced": per(refs, hyps, merge_devoiced=True),
           "per_with_pau": per(refs, hyps, drop=()), "n": len(ds)}
    if isinstance(ds, SynthSet):  # 実データ（FLEURS 等）の文は結果ファイルに残さない（データ由来物のライセンスが未決定のため）
        res["example"] = {"ref": " ".join(refs[0]), "hyp": " ".join(hyps[0])}
    return res


def init_from(model, path: str) -> None:
    """既存の重みで初期化する。語彙が増えた場合は出力層の既存行だけ引き継ぐ。"""
    ck = torch.load(path, map_location="cpu")
    sd = ck["state_dict"]
    own = model.state_dict()
    for k, v in sd.items():
        if k in own and own[k].shape != v.shape:
            w = own[k].clone()
            w[: v.shape[0]] = v
            sd[k] = w
    model.load_state_dict(sd)
    print(f"init from {path} (vocab {len(ck['vocab'])} -> {len(vocab.SYMBOLS)})", flush=True)


def train_ctc(a, data: Path) -> dict:
    rng = np.random.default_rng(a.seed)
    tr, dev = open_set(data, a.train_split), open_set(data, "dev")
    model = PhonemeCTC(len(vocab.SYMBOLS))
    if a.init:
        init_from(model, a.init)
    fit_cmvn(model, tr, rng)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-2)
    ctc = torch.nn.CTCLoss(blank=0, zero_infinity=True)
    labels = [torch.from_numpy(vocab.encode(r["phonemes"])) for r in tr.rows]
    # 長さの近いものをまとめてパディングを減らす
    order = np.argsort(np.diff(tr.off))
    batches = [order[i: i + a.batch] for i in range(0, len(order), a.batch)]
    total_steps = a.max_epochs * len(batches)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=total_steps, pct_start=0.1)
    hist, t0, step, audio_s, best = [], time.time(), 0, 0.0, None
    deadline = t0 + a.minutes * 60
    for ep in range(a.max_epochs):
        model.train()
        rng.shuffle(batches)
        tl, tn, te = 0.0, 0, time.time()
        for b in batches:
            wavs = [augment_wav(tr.wav(int(i)), rng, a.p_noise, a.p_speed) for i in b]
            audio_s += sum(len(w) for w in wavs) / 16000
            f, lens = batch_feats(wavs)
            f = spec_augment(f, lens, rng)
            ys = [labels[int(i)] for i in b]
            # pack_padded は CPU で約 5.7 倍遅い（ML-0009 前の測定）。長さ順バッチなので --no-pack で省ける
            lp = torch.log_softmax(model.logits(f, lens if a.pack else None), -1).transpose(0, 1)
            loss = ctc(lp, torch.cat(ys), model.out_lengths(lens), torch.tensor([len(y) for y in ys]))
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            sched.step()
            step += 1
            tl += loss.item() * len(b)
            tn += len(b)
        ev = ctc_eval(model, dev, 7, noisy=False)
        rec = {"epoch": ep + 1, "train_loss": tl / tn, "dev_per": ev["per"], "dev_per_merge_devoiced": ev["per_merge_devoiced"], "epoch_s": time.time() - te, "elapsed_s": time.time() - t0}
        hist.append(rec)
        print(json.dumps(rec), flush=True)
        if best is None or ev["per"] < best[0]:
            best = (ev["per"], {k: v.clone() for k, v in model.state_dict().items()})
        if time.time() > deadline:
            break
    train_s = time.time() - t0
    model.load_state_dict(best[1])
    res = {"params": n_params(model), "epochs_run": len(hist), "steps": step, "train_seconds": train_s,
           "train_audio_hours_seen": audio_s / 3600, "audio_s_per_s": audio_s / train_s, "s_per_step": train_s / step,
           "history": hist}
    for name, noisy in [("test", False), ("test", True), ("test_shift", False)] if a.eval_test else []:
        if not any((data / f"{name}{ext}").exists() for ext in (".jsonl", "_audio.npy")):
            continue
        res[f"{name}{'_noisy' if noisy else ''}"] = ctc_eval(model, open_set(data, name), 11, noisy)
    return model, res


# ---------------- VAD ----------------

def labelled_clip(ds, rng: np.random.Generator, max_s: float = 8.0, i: int | None = None) -> tuple[np.ndarray, np.ndarray]:
    """DE の synth_vad など、vad 区間ラベル付きマニフェストからランダムに切り出す（10ms フレーム、中心 t*0.01s）。"""
    i = int(rng.integers(len(ds))) if i is None else i
    x = ds.wav(i)
    n = min(len(x), int(max_s * 16000))
    s0 = int(rng.integers(0, len(x) - n + 1))
    x = x[s0: s0 + n]
    t = (np.arange(1 + n // HOP) * HOP + s0) / 16000
    y = np.zeros(t.size, np.uint8)
    for a, b in ds.rows[i]["vad"] or []:
        y[(t >= a) & (t < b)] = 1
    x = x * 10 ** (rng.uniform(-20, 0) / 20) / max(np.abs(x).max(), 1e-4)
    return x.astype(np.float32), y


def vad_clip(ds, rng: np.random.Generator, max_s: float = 8.0) -> tuple[np.ndarray, np.ndarray]:
    if ds.rows and ds.rows[0].get("dataset") == "synth_vad":
        return labelled_clip(ds, rng, max_s)
    parts, labs = [], []
    total = 0

    def gap(sec):
        n = int(sec * 16000) // HOP * HOP
        parts.append(np.zeros(n, np.float32))
        labs.append(np.zeros(n // HOP, np.uint8))
        return n

    total += gap(rng.uniform(0.2, 1.5))
    for _ in range(int(rng.integers(1, 4))):
        w = ds.wav(int(rng.integers(len(ds))))
        w = w[: len(w) // HOP * HOP]
        if total + len(w) > max_s * 16000:
            break
        y = vad_labels(w)[: len(w) // HOP]
        parts.append(w)
        labs.append(y)
        total += len(w)
        total += gap(rng.uniform(0.2, 1.2))
    x = np.concatenate(parts)
    y = np.concatenate(labs)
    y = np.concatenate([y, y[-1:]])  # フレーム数を 1 + n//160 に合わせる
    ref = float(np.sqrt(np.mean(x[np.repeat(y[:-1], HOP).astype(bool)] ** 2)) + 1e-9) if y.any() else 0.05
    if rng.random() < 0.85:
        x = mix_snr(x, noise(len(x), rng), float(rng.uniform(0, 30)), ref)
    x = x * 10 ** (rng.uniform(-30, 0) / 20) / max(np.abs(x).max(), 1e-4)
    return x.astype(np.float32), y


def energy_vad(f: np.ndarray, x: np.ndarray) -> np.ndarray:
    """比較用ベースライン：フレームエネルギーが下位10%点 +12dB を超えたら発話。"""
    pad = np.pad(x, (200, 200))
    n = f.shape[0]
    idx = np.minimum(np.arange(400)[None, :] + HOP * np.arange(n)[:, None], len(pad) - 1)
    db = 10 * np.log10(np.mean(pad[idx] ** 2, axis=1) + 1e-12)
    return db > np.percentile(db, 10) + 12


def vad_eval(model, ds, seed: int, n: int = 200) -> dict:
    rng = np.random.default_rng(seed)
    model.eval()
    yt, yp, yb = [], [], []
    with torch.no_grad():
        for _ in range(n):
            x, y = vad_clip(ds, rng)
            f, _ = batch_feats([x])
            p = model(f)[0].numpy()
            yt.append(y)
            yp.append(p > 0.5)
            yb.append(energy_vad(f[0].numpy(), x))
    yt, yp, yb = map(np.concatenate, (yt, yp, yb))
    return {"model": frame_prf(yt, yp), "energy_baseline": frame_prf(yt, yb), "clips": n}


def train_vad(a, data: Path):
    rng = np.random.default_rng(a.seed)
    tr, dev = open_set(data, a.train_split, need_phonemes=False), open_set(data, "dev", need_phonemes=False)
    model = TinyVAD()
    if a.init:
        init_from(model, a.init)
    fit_cmvn(model, tr, rng)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr)
    hist, t0, step, audio_s, best = [], time.time(), 0, 0.0, None
    deadline = t0 + a.minutes * 60
    for ep in range(a.max_epochs):
        model.train()
        tl, te = 0.0, time.time()
        for _ in range(a.steps_per_epoch):
            clips = [vad_clip(tr, rng) for _ in range(a.batch)]
            f, lens = batch_feats([c[0] for c in clips])
            audio_s += sum(len(c[0]) for c in clips) / 16000
            y = torch.zeros(f.shape[:2])
            mask = torch.zeros(f.shape[:2])
            for i, (_, yy) in enumerate(clips):
                y[i, : len(yy)] = torch.from_numpy(yy.astype(np.float32))
                mask[i, : len(yy)] = 1
            lg = model.logits(f, lens)
            loss = (torch.nn.functional.binary_cross_entropy_with_logits(lg, y, reduction="none") * mask).sum() / mask.sum()
            opt.zero_grad()
            loss.backward()
            opt.step()
            step += 1
            tl += loss.item()
        ev = vad_eval(model, dev, 7, n=100)
        rec = {"epoch": ep + 1, "train_loss": tl / a.steps_per_epoch, "dev_f1": ev["model"]["f1"], "epoch_s": time.time() - te}
        hist.append(rec)
        print(json.dumps(rec), flush=True)
        if best is None or ev["model"]["f1"] > best[0]:
            best = (ev["model"]["f1"], {k: v.clone() for k, v in model.state_dict().items()})
        if time.time() > deadline:
            break
    train_s = time.time() - t0
    model.load_state_dict(best[1])
    res = {"params": n_params(model), "epochs_run": len(hist), "steps": step, "train_seconds": train_s,
           "audio_s_per_s": audio_s / train_s, "s_per_step": train_s / step, "history": hist,
           "test": vad_eval(model, open_set(data, "test", need_phonemes=False), 11, n=300)}
    if (data / "test_shift_audio.npy").exists():
        res["test_shift"] = vad_eval(model, open_set(data, "test_shift"), 12, n=300)
    return model, res


def data_kind(data: Path) -> str:
    """結果ファイルに残すデータ種別。合成と実音声の結果を混同しないためのラベル。"""
    if any(data.glob("*_audio.npy")):
        return "synthetic (pyopenjtalk-plus TTS, single voice) - not a real-speech result"
    if "synth_vad" in data.as_posix():
        return "DE synth_vad: real FLEURS speech composited with silence/RIR/synthetic noise; labels automatic"
    return "real speech (DE manifest); labels automatic (not gold)"


def main() -> None:
    import sys
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("task", choices=["ctc", "vad"])
    ap.add_argument("--data", required=True)
    ap.add_argument("--exp", required=True)
    ap.add_argument("--name", default=None, help="models/<name>/ (既定: ctc→phoneme_ctc, vad→vad_tiny)")
    ap.add_argument("--minutes", type=float, default=20)
    ap.add_argument("--max-epochs", type=int, default=40)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--steps-per-epoch", type=int, default=100)
    ap.add_argument("--threads", type=int, default=6)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--init", "--init-vad", dest="init", default=None, help="初期化に使う model.pt")
    ap.add_argument("--train-split", default="train")
    ap.add_argument("--p-noise", type=float, default=0.6)
    ap.add_argument("--no-pack", dest="pack", action="store_false", help="CTC 学習で pack_padded を使わない（高速）")
    ap.add_argument("--no-test", dest="eval_test", action="store_false", help="学習後に test を評価しない")
    ap.add_argument("--p-speed", type=float, default=0.0, help="スピード変換（0.85〜1.15 倍）をかける確率（CTC のみ）")
    a = ap.parse_args()
    torch.manual_seed(a.seed)
    torch.set_num_threads(a.threads)
    a.lr = a.lr or (2e-3 if a.task == "ctc" else 3e-3)
    name = a.name or ("phoneme_ctc" if a.task == "ctc" else "vad_tiny")
    data = Path(a.data)
    model, res = (train_ctc if a.task == "ctc" else train_vad)(a, data)
    wdir = KOTONE_ROOT / "models" / name / "weights"
    wdir.mkdir(parents=True, exist_ok=True)
    torch.save({"task": a.task, "state_dict": model.state_dict(), "vocab": vocab.SYMBOLS}, wdir / "model.pt")
    res.update({"experiment": a.exp, "task": a.task, "model": name, "data": str(data).replace("\\", "/"),
                "data_kind": data_kind(data),
                "args": {k: v for k, v in vars(a).items()}, "peak_rss_mb": peak_rss_mb(), "env": env_info(),
                "git": git_info(), "data_fingerprint": data_fingerprint(data)})
    edir = KOTONE_ROOT / "experiments" / "ml" / a.exp
    edir.mkdir(parents=True, exist_ok=True)
    (edir / "result.json").write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8", newline="\n")
    print(json.dumps({k: v for k, v in res.items() if k not in ("history", "env", "args")}, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
