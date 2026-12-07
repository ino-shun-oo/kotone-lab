"""Kotone 0.1-alpha integration evaluation suite.

Runs each measurement in a fresh subprocess (clean process-lifetime peak RAM), sequentially
(never alongside training: check CPU load first), and writes one JSON per item plus a
Markdown summary.

  python -m kotone_bench.suite --out benchmarks/results/alpha-<date>
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

from . import env
from .leakage import sha256_file

SYNTH_VAD = "datasets/synth_vad/processed/manifests/test.jsonl"
FLEURS_TEST = "datasets/fleurs_ja/processed/manifests/test.jsonl"
FREEZES = {"fleurs_ja": "datasets/fleurs_ja/test_freeze.json", "synth_vad": "datasets/synth_vad/test_freeze.json"}

VADS = [
    ("qa_energy", "kotone_bench.baselines:EnergyVAD", []),
    ("se_energy", "kotone.vad:detect", []),
    ("ml_vad_tiny", "kotone.vad:detect", ["model=vad_tiny"]),
]
MODEL_DIRS = ["models/vad_tiny", "models/phoneme_ctc"]  # all files (model.onnx is what kotone loads)
ASRS = [("ml_phoneme_ctc", "kotone.asr:transcribe", ["model=phoneme_ctc"])]


def _run(args: list[str], out: Path) -> dict:
    root = env.repo_root()
    e = dict(os.environ)
    e["PYTHONPATH"] = os.pathsep.join([str(root / "benchmarks"), str(root / "src"), e.get("PYTHONPATH", "")])
    r = subprocess.run([sys.executable, "-m", "kotone_bench", *args, "--out", str(out)], cwd=root, env=e,
                       capture_output=True, text=True, encoding="utf-8", errors="replace")
    if r.returncode != 0 or not out.is_file():
        return {"error": (r.stderr or r.stdout)[-1500:]}
    return json.loads(out.read_text(encoding="utf-8"))


def _kw(items: list[str]) -> list[str]:
    return [x for kv in items for x in ("--model-kw", kv)]


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True)
    p.add_argument("--asr-limit", type=int)
    p.add_argument("--experiment-id", default="EXP-P0-QA-002")
    a = p.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    root = env.repo_root()
    res: dict = {"environment": env.capture(), "experiment_id": a.experiment_id,
                 "model_files": {str(f.relative_to(root).as_posix()): sha256_file(f)
                                 for d in MODEL_DIRS if (root / d).is_dir()
                                 for f in sorted((root / d).rglob("*")) if f.is_file()},
                 "items": {}}

    res["freeze"] = {}
    for ds, fz in FREEZES.items():
        if not (root / fz).is_file():
            res["freeze"][ds] = ""
            continue
        res["freeze"][ds] = subprocess.run(
            [sys.executable, "-m", "kotone_bench", "freeze", fz], cwd=root,
            env={**os.environ, "PYTHONPATH": str(root / "benchmarks")}, capture_output=True,
            text=True).stdout
    for name, spec, kw in VADS:
        res["items"][f"vad_synthetic_{name}"] = _run(
            ["vad", "--model", spec, *_kw(kw), "--n-utts", "30", "--repeats", "5", "--experiment-id",
             a.experiment_id], out / f"vad_synthetic_{name}.json")
        for lf in ("vad", "utt"):
            res["items"][f"vad_synthvad-{lf}_{name}"] = _run(
                ["vad-manifest", SYNTH_VAD, "--model", spec, *_kw(kw), "--label-field", lf, "--experiment-id",
                 a.experiment_id], out / f"vad_synthvad-{lf}_{name}.json")
    for name, spec, kw in ASRS:
        lim = ["--limit", str(a.asr_limit)] if a.asr_limit else []
        res["items"][f"asr_fleurs_{name}"] = _run(
            ["asr-run", FLEURS_TEST, "--model", spec, *_kw(kw), *lim, "--experiment-id", a.experiment_id],
            out / f"asr_fleurs_{name}.json")
    meta = {k: v for k, v in res.items() if k != "items"}
    meta["item_files"] = sorted(k + ".json" for k in res["items"])
    (out / "suite.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1) + "\n", encoding="utf-8",
                                    newline="\n")
    (out / "summary.md").write_text(summarize(res), encoding="utf-8", newline="\n")
    sys.stdout.buffer.write(summarize(res).encode("utf-8", "replace"))
    return 0


def _f(x, nd=3):
    return "—" if x is None else (f"{x:.{nd}f}" if isinstance(x, float) else str(x))


def _freeze_line(out: str) -> str:
    try:
        d = json.loads(out)
    except ValueError:
        return "not available (no freeze file or no output)"
    return f"version {d.get('version')}, n={d.get('n_frozen')}, verdict {d.get('verdict')}"


def summarize(res: dict) -> str:
    g = res["environment"]["git"]
    L = [f"# Kotone 0.1-alpha 統合評価", "",
         f"- commit: {g['commit']} (bench code dirty: {g.get('bench_code_dirty')})",
         f"- {res['environment']['os']} / Python {res['environment']['python']} / CPUs {res['environment']['logical_cpus']}",
         f"- runtime kotone: {res['environment'].get('runtime', {}).get('kotone')}",
         f"- experiment: {res.get('experiment_id')}",
         *[f"- {ds} test freeze: {_freeze_line(o)}" for ds, o in res.get("freeze", {}).items()],
         *[f"- model file `{k}` sha256 {v[:16]}…" for k, v in res.get("model_files", {}).items()],
         "", "## VAD", "",
         "| モデル | データ | frame F1 | event F1 | 誤切断率 | 遅延判定率 | 見逃し率 | EOU miss | 誤EOU/クリップ | EOU遅延P50 | RTF | Peak RAM MiB | 備考 |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for k, r in res["items"].items():
        if not k.startswith("vad_"):
            continue
        if "error" in r:
            L.append(f"| {k} | — | ERROR | | | | | | | | | | {r['error'].splitlines()[-1][:80]} |")
            continue
        x = r["results"]
        rtf = x["rtf"]["median"] if isinstance(x["rtf"], dict) else x["rtf"]
        mem = x["resources"]["memory"]
        pk = mem.get("peak_working_set_bytes") or mem.get("peak_rss_bytes")
        eou = x.get("eou") or {}
        data = "合成信号" if k.startswith("vad_synthetic") else f"synth_vad test ({k.split('-')[1].split('_')[0]})"
        L.append(f"| {k.split('_', 2)[2]} | {data} | {_f(x['frame']['f1'])} | "
                 f"{_f(x['event']['f1'])} | {_f(x['endpoint']['early_cut_rate'])} | {_f(x['endpoint']['late_rate'])} | "
                 f"{_f(x['endpoint']['miss_rate'])} | {_f(eou.get('miss_rate'))} | {_f(eou.get('false_eou_per_clip'), 2)} | "
                 f"{_f((eou.get('delay_s') or {}).get('p50'))} | {_f(rtf, 4)} | "
                 f"{_f(pk / 2**20 if pk else None, 0)} | {'; '.join(r['anomalies'])[:120]} |")
    L += ["", "## ASR（FLEURS ja test）", "",
          "| モデル | n | PER | PER 95%CI | Kana CER | CER(漢字かな, 参考) | RTF | Peak RAM MiB | 備考 |",
          "|---|---|---|---|---|---|---|---|---|"]
    for k, r in res["items"].items():
        if not k.startswith("asr_"):
            continue
        if "error" in r:
            L.append(f"| {k} | ERROR | | | | | | | {r['error'].splitlines()[-1][:80]} |")
            continue
        x = r["results"]
        mem = x["resources"]["memory"]
        pk = mem.get("peak_working_set_bytes") or mem.get("peak_rss_bytes")
        ci = x.get("per_ci95")
        L.append(f"| {k.split('_', 2)[2]} | {r['conditions']['n_utts']} | {_f((x.get('per') or {}).get('rate'))} | "
                 f"{'—' if not ci else f'{ci[0]:.3f}–{ci[1]:.3f}'} | {_f((x.get('kana_cer') or {}).get('rate'))} | "
                 f"{_f(x['cer']['rate'])} | {_f(x['rtf'], 4)} | {_f(pk / 2**20 if pk else None, 0)} | "
                 f"{'; '.join(r['anomalies'])[:120]} |")
    L += ["", "注：合成信号での値はパイプライン検証用です。PER・Kana CER の参照は自動ラベル（pyopenjtalk-plus）で、正解ラベル（gold）ではありません。"
          "PER は pau を除外し、無声化母音を小文字に統合して計算しています。VRAM は測定していません。",
          "synth_vad の `vad` ラベルは発話内部の区切りが自動検出（音声活動の評価用）、`utt` は発話領域全体で構成上正確（終端検出・EOU の評価用。"
          "発話内の休止で区間を分割する VAD は `utt` に対し誤切断として数えられる）。", ""]
    return "\n".join(L)


if __name__ == "__main__":
    sys.exit(main())
