"""CLI: python -m kotone_bench {vad,vad-manifest,asr,asr-run,freeze,leak} ...  (run with PYTHONPATH=benchmarks)"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

from . import adapters, bench, env, leakage


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="kotone_bench")
    sub = p.add_subparsers(dest="cmd", required=True)

    v = sub.add_parser("vad", help="synthetic-corpus VAD benchmark")
    v.add_argument("--model", default="kotone_bench.baselines:EnergyVAD")
    v.add_argument("--model-kw", action="append", help="model keyword argument key=value (repeatable)")
    v.add_argument("--n-utts", type=int, default=30)
    v.add_argument("--seed", type=int, default=0)
    v.add_argument("--repeats", type=int, default=3)
    v.add_argument("--chunk-ms", type=int, default=20)
    v.add_argument("--experiment-id")
    v.add_argument("--out", help="JSON output path (default .tmp/bench/<time>-vad.json)")

    a = sub.add_parser("asr", help="score hypothesis JSONL against reference JSONL")
    a.add_argument("--ref", required=True)
    a.add_argument("--hyp", required=True)
    a.add_argument("--experiment-id")
    a.add_argument("--out")

    vm = sub.add_parser("vad-manifest", help="VAD on a DE manifest with vad labels")
    vm.add_argument("manifest")
    vm.add_argument("--model", default="kotone_bench.baselines:EnergyVAD")
    vm.add_argument("--model-kw", action="append")
    vm.add_argument("--label-field", default="vad", help="reference segments field (e.g. utt for synth_vad exact labels)")
    vm.add_argument("--limit", type=int)
    vm.add_argument("--experiment-id")
    vm.add_argument("--out")

    ar = sub.add_parser("asr-run", help="run an ASR model over a manifest and score it")
    ar.add_argument("manifest")
    ar.add_argument("--model", default="kotone.asr:transcribe")
    ar.add_argument("--model-kw", action="append")
    ar.add_argument("--limit", type=int)
    ar.add_argument("--experiment-id")
    ar.add_argument("--out")

    fz = sub.add_parser("freeze", help="verify a frozen test list (ids + SHA-256)")
    fz.add_argument("freeze_json")

    k = sub.add_parser("leak", help="manifest leakage check")
    k.add_argument("manifest", nargs="+", help="one or more JSONL manifests (checked together)")
    k.add_argument("--audio-root")
    k.add_argument("--verify-hash", action="store_true")

    args = p.parse_args(argv)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    default_dir = env.repo_root() / ".tmp" / "bench"

    if args.cmd == "vad":
        rec = bench.run_vad(args.model, adapters.parse_kwargs(args.model_kw), n_utts=args.n_utts, seed=args.seed,
                            repeats=args.repeats, chunk_ms=args.chunk_ms, experiment_id=args.experiment_id)
        out = bench.write_json(rec, args.out or default_dir / f"{stamp}-vad.json")
        print(bench.summarize_vad(rec))
        print(f"record: {out}")
    elif args.cmd == "asr":
        rec = bench.score_asr(args.ref, args.hyp, args.experiment_id)
        out = bench.write_json(rec, args.out or default_dir / f"{stamp}-asr.json")
        print(json.dumps(rec["results"], ensure_ascii=False, indent=2, default=str))
        print(f"record: {out}")
    elif args.cmd == "vad-manifest":
        rec = bench.run_vad_manifest(args.manifest, args.model, adapters.parse_kwargs(args.model_kw), args.limit,
                                     experiment_id=args.experiment_id, label_field=args.label_field)
        out = bench.write_json(rec, args.out or default_dir / f"{stamp}-vad-manifest.json")
        print(json.dumps({k: v for k, v in rec["results"].items() if k != "resources"}, ensure_ascii=False,
                         indent=2, default=str))
        for a in rec["anomalies"]:
            print(f"anomaly: {a}")
        print(f"record: {out}")
    elif args.cmd == "asr-run":
        out = Path(args.out or default_dir / f"{stamp}-asr-run.json")
        rec = bench.run_asr(args.manifest, args.model, adapters.parse_kwargs(args.model_kw), args.limit,
                            args.experiment_id, hyp_out=out.with_suffix(".hyp.jsonl"))
        bench.write_json(rec, out)
        print(json.dumps({k: v for k, v in rec["results"].items() if k != "resources"}, ensure_ascii=False,
                         indent=2, default=str))
        for a in rec["anomalies"]:
            print(f"anomaly: {a}")
        print(f"record: {out}")
    elif args.cmd == "freeze":
        rep = leakage.verify_freeze(args.freeze_json, env.repo_root())
        print(json.dumps(rep, ensure_ascii=False, indent=2))
        return 0 if rep["verdict"] == "PASS" else 1
    elif args.cmd == "leak":
        rows = [e for m in args.manifest for e in leakage.load_manifest(m)]
        rep = leakage.check(rows, args.audio_root, args.verify_hash,
                            manifest_path=args.manifest[0] if len(args.manifest) == 1 else None)
        print(json.dumps(rep, ensure_ascii=False, indent=2))
        return 0 if rep["verdict"] != "FAIL" else 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
