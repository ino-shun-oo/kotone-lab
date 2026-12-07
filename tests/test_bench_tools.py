import json
import math
import shutil
import unittest
import uuid

import tests
from kotone_bench import adapters, bench, leakage, metrics, resources, stats, synth
from kotone_bench.baselines import EnergyVAD


class StatsTest(unittest.TestCase):
    def test_describe(self):
        d = stats.describe([1.0, 2.0, 3.0, 4.0, 100.0])
        self.assertEqual(d["median"], 3.0)
        self.assertEqual(d["outliers_3iqr"], 1)

    def test_bootstrap_deterministic(self):
        v = [float(i) for i in range(50)]
        self.assertEqual(stats.bootstrap_ci(v, seed=1), stats.bootstrap_ci(v, seed=1))
        lo, hi = stats.bootstrap_ci(v)
        self.assertLess(lo, 24.5)
        self.assertGreater(hi, 24.5)

    def test_paired_diff(self):
        refs = ["あいうえお"] * 30
        a = metrics.cer(refs, refs).per_utt
        b = metrics.cer(refs, ["あいうえか"] * 30).per_utt
        d = stats.paired_rate_diff_ci(a, b)
        self.assertAlmostEqual(d["diff"], 0.2)
        self.assertTrue(d["significant"])
        self.assertFalse(stats.paired_rate_diff_ci(a, a)["significant"])


class SynthTest(unittest.TestCase):
    def setUp(self):
        self.dir = tests.TMP / uuid.uuid4().hex
        self.dir.mkdir(parents=True)

    def tearDown(self):
        shutil.rmtree(self.dir, ignore_errors=True)

    def test_deterministic_and_spec(self):
        a = synth.make_utterance(3, pause_inside=True)
        b = synth.make_utterance(3, pause_inside=True)
        self.assertEqual(list(a.samples[:100]), list(b.samples[:100]))
        self.assertEqual(a.sr, 16000)
        self.assertEqual(a.samples.typecode, "f")
        self.assertTrue(all(-1.0 <= v <= 1.0 for v in a.samples))
        self.assertEqual(len(a.f0), 400)
        self.assertTrue(any(f > 0 for f in a.f0))

    def test_wav_roundtrip(self):
        u = synth.make_utterance(1, duration=2.0, n_segments=1)
        p = self.dir / "a.wav"
        synth.write_wav(p, u.samples)
        x, sr = synth.read_wav(p)
        self.assertEqual(sr, 16000)
        self.assertEqual(len(x), len(u.samples))
        self.assertLess(metrics.max_abs_diff(x, u.samples), 2 / 32768)

    def test_speech_energy_in_segments(self):
        u = synth.make_utterance(5, n_segments=1, snr_db=20)
        s, e = u.segments[0]

        def rms(a, b):
            seg = u.samples[int(a * u.sr):int(b * u.sr)]
            return math.sqrt(sum(v * v for v in seg) / len(seg))

        self.assertGreater(rms(s, e), 5 * rms(0.0, s - 0.05))


class EnergyVADTest(unittest.TestCase):
    def test_detects_synthetic_segments(self):
        corpus = synth.make_corpus(6, seed=2)
        vad = EnergyVAD()
        tp = fp = fn = 0
        for u in corpus:
            f = metrics.frame_prf1(u.segments, vad.detect(u.samples, u.sr), u.duration)
            tp, fp, fn = tp + f["tp"], fp + f["fp"], fn + f["fn"]
        self.assertGreater(metrics.prf1(tp, fp, fn)["f1"], 0.8)

    def test_streaming_equals_offline(self):
        u = synth.make_utterance(7, n_segments=2)
        vad = EnergyVAD()
        off = vad.detect(u.samples, u.sr)
        vad.reset()
        on = []
        for i in range(0, len(u.samples), 320):
            on += vad.process(u.samples[i:i + 320])
        on += vad.flush()
        self.assertEqual(off, on)

    def test_wrong_sr(self):
        with self.assertRaises(ValueError):
            EnergyVAD().detect([0.0] * 100, 8000)


class AdapterTest(unittest.TestCase):
    def test_load_class_and_function(self):
        m = adapters.load_vad("kotone_bench.baselines:EnergyVAD")
        self.assertTrue(adapters.supports_streaming(m))
        f = adapters.load_vad("tests.test_bench_tools:_fake_detect")
        self.assertTrue(adapters.is_mock(f))
        self.assertEqual(adapters.to_segments(f.detect([0.0], 16000)), [(0.5, 1.0)])

    def test_to_segments_forms(self):
        class S:
            start, end = 1, 2
        self.assertEqual(adapters.to_segments([{"start": 0, "end": 1}, S(), [3, 4, 0.9]]),
                         [(0.0, 1.0), (1.0, 2.0), (3.0, 4.0)])

    def test_bad_spec(self):
        with self.assertRaises(ValueError):
            adapters.load("no_colon")


def _fake_detect(samples, sr, **kw):
    return [(0.5, 1.0)]


def _fake_transcribe(samples, sr, prefix=""):
    return {"text": prefix + "アイ", "phonemes": ["a", "pau", "I"], "is_mock": False}


_fake_detect.is_mock = True


class ResourcesTest(unittest.TestCase):
    def test_meter(self):
        with resources.Meter() as m:
            sum(range(10000))
        r = m.result
        self.assertGreaterEqual(r["wall_s"], 0)
        self.assertNotIn("error", r["memory"])
        self.assertFalse(r["gpu"]["measured"])  # never silently 0


class LeakageTest(unittest.TestCase):
    def setUp(self):
        self.dir = tests.TMP / uuid.uuid4().hex
        self.dir.mkdir(parents=True)

    def tearDown(self):
        shutil.rmtree(self.dir, ignore_errors=True)

    def _write(self, rows):
        p = self.dir / "m.jsonl"
        p.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows), encoding="utf-8")
        return p

    def test_clean(self):
        rows = [{"id": "a", "audio": "a.wav", "split": "train", "speaker": "s1", "text": "今日は晴れです"},
                {"id": "b", "audio": "b.wav", "split": "test", "speaker": "s2", "text": "明日の天気は雨"}]
        rep = leakage.check(rows, manifest_path=self._write(rows))
        self.assertEqual(rep["verdict"], "PASS")
        self.assertEqual(len(rep["manifest_sha256"]), 64)

    def test_speaker_and_text_overlap(self):
        rows = [{"id": "a", "audio": "a.wav", "split": "train", "speaker": "s1", "text": "今日は晴れです。"},
                {"id": "b", "audio": "b.wav", "split": "test", "speaker": "s1", "text": "今日は、晴れです"},
                {"id": "a", "audio": "c.wav", "split": "dev", "speaker": "s3", "text": "別の文"}]
        rep = leakage.check(rows)
        self.assertEqual(rep["verdict"], "FAIL")
        self.assertIn("speaker_overlap", rep["problems"])
        self.assertIn("text_overlap", rep["problems"])
        self.assertEqual(rep["problems"]["duplicate_ids"], ["a"])

    def test_near_duplicate_and_hash(self):
        audio = self.dir / "x.wav"
        audio.write_bytes(b"RIFF0000")
        rows = [{"id": "a", "audio": "x.wav", "split": "train", "speaker": "s1",
                 "text": "日本語の音声認識の研究を進めています", "sha256": "0" * 64},
                {"id": "b", "audio": "missing.wav", "split": "test", "speaker": "s2",
                 "text": "日本語の音声認識の研究を進めていますね"}]
        rep = leakage.check(rows, audio_root=self.dir, verify_hash=True)
        self.assertIn("near_duplicate_text", rep["problems"])
        self.assertIn("hash_mismatch", rep["problems"])
        self.assertIn("missing_audio", rep["problems"])

    def test_missing_speaker_is_warn(self):
        rows = [{"id": "a", "audio": "a.wav", "split": "train", "text": "あ"},
                {"id": "b", "audio": "b.wav", "split": "test", "text": "い"}]
        self.assertEqual(leakage.check(rows)["verdict"], "WARN")


class BenchSmokeTest(unittest.TestCase):
    def setUp(self):
        self.dir = tests.TMP / uuid.uuid4().hex
        self.dir.mkdir(parents=True)

    def tearDown(self):
        shutil.rmtree(self.dir, ignore_errors=True)

    def test_vad_bench(self):
        rec = bench.run_vad(n_utts=4, repeats=2, warmup=1)
        r = rec["results"]
        self.assertEqual(r["label"], "MEASURED")
        self.assertEqual(rec["verdict_qa"], "NOT VERIFIED")
        self.assertTrue(r["streaming"]["supported"])
        self.assertIn("commit", rec["environment"]["git"])
        p = bench.write_json(rec, self.dir / "vad.json")
        self.assertTrue(json.loads(p.read_text(encoding="utf-8"))["results"])
        self.assertIn("frame F1", bench.summarize_vad(rec))

    def test_mock_flagged(self):
        rec = bench.run_vad("tests.test_bench_tools:_fake_detect", n_utts=3, repeats=1, warmup=0)
        self.assertTrue(any("mock" in a for a in rec["anomalies"]))
        self.assertFalse(rec["results"]["streaming"]["supported"])

    def test_freeze_and_vad_manifest(self):
        rel = self.dir.relative_to(tests.ROOT).as_posix()
        rows = []
        for i in range(3):
            u = synth.make_utterance(40 + i, n_segments=1 + i % 2)
            synth.write_wav(self.dir / f"{i}.wav", u.samples)
            rows.append({"id": f"t-{i}", "split": "test", "audio": f"{rel}/{i}.wav", "speaker": None,
                         "text": None, "vad": [list(s) for s in u.segments],
                         "label_source": {"vad": "synthetic:exact"}})
        man = self.dir / "test.jsonl"
        man.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
        files = {r["id"]: leakage.sha256_file(tests.ROOT / r["audio"]) for r in rows}
        fz = self.dir / "freeze.json"
        fz.write_text(json.dumps({"manifest": f"{rel}/test.jsonl", "manifest_sha256": leakage.sha256_file(man),
                                  "files": files}), encoding="utf-8")
        self.assertEqual(leakage.verify_freeze(fz, tests.ROOT)["verdict"], "PASS")
        files["t-0"] = "0" * 64
        fz.write_text(json.dumps({"manifest": f"{rel}/test.jsonl", "manifest_sha256": leakage.sha256_file(man),
                                  "files": files}), encoding="utf-8")
        self.assertEqual(leakage.verify_freeze(fz, tests.ROOT)["hash_mismatch"], ["t-0"])

        rec = bench.run_vad_manifest(str(man))
        self.assertEqual(rec["conditions"]["n_utts"], 3)
        self.assertGreater(rec["results"]["frame"]["f1"], 0.8)
        self.assertFalse(rec["anomalies"])

    def test_asr_null_labels_and_phonemes_key(self):
        ref = self.dir / "ref.jsonl"
        hyp = self.dir / "hyp.jsonl"
        ref.write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in [
            {"id": "1", "text": "あい", "phonemes": "a i", "label_source": {"phonemes": "auto:pyopenjtalk"}},
            {"id": "2", "text": None, "phonemes": None}]), encoding="utf-8")
        hyp.write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in [
            {"id": "1", "text": "あい", "phonemes": "a"}, {"id": "2", "text": "う"}]), encoding="utf-8")
        r = bench.score_asr(str(ref), str(hyp))["results"]
        self.assertEqual(r["cer"]["n_utts"], 1)  # null reference skipped
        self.assertAlmostEqual(r["per"]["rate"], 0.5)
        self.assertIn("reference_note", r)

    def test_fold_phonemes(self):
        self.assertEqual(bench.fold_phonemes("k I pau sh A"), "k i sh a")
        self.assertIsNone(bench.fold_phonemes(None))

    def test_asr_run(self):
        rel = self.dir.relative_to(tests.ROOT).as_posix()
        u = synth.make_utterance(80, duration=2.0, n_segments=1)
        synth.write_wav(self.dir / "a.wav", u.samples)
        man = self.dir / "m.jsonl"
        man.write_text(json.dumps({"id": "a", "split": "test", "audio": f"{rel}/a.wav", "text": "愛",
                                   "kana": "アイ", "phonemes": "a i"}, ensure_ascii=False), encoding="utf-8")
        rec = bench.run_asr(str(man), "tests.test_bench_tools:_fake_transcribe", {"prefix": ""},
                            hyp_out=self.dir / "h.jsonl")
        r = rec["results"]
        self.assertEqual(r["kana_cer"]["rate"], 0.0)
        self.assertEqual(r["per"]["rate"], 0.0)  # pau dropped, devoiced I folded
        self.assertGreater(r["rtf"], 0)
        self.assertTrue((self.dir / "h.jsonl").is_file())

    def test_parse_kwargs(self):
        from kotone_bench import adapters as A
        self.assertEqual(A.parse_kwargs(["model=vad_tiny", "th=0.5", "n=3"]), {"model": "vad_tiny", "th": 0.5, "n": 3})

    def test_asr_score(self):
        ref = self.dir / "ref.jsonl"
        hyp = self.dir / "hyp.jsonl"
        ref.write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in [
            {"id": "1", "text": "今日は晴れ", "kana": "きょうははれ", "phones": "ky o o w a h a r e"},
            {"id": "2", "text": "雨です", "kana": "あめです", "phones": "a m e d e s u"}]), encoding="utf-8")
        hyp.write_text(json.dumps({"id": "1", "text": "今日は晴れ", "kana": "キョウワハレ",
                                   "phones": "ky o o w a h a r e"}, ensure_ascii=False), encoding="utf-8")
        rec = bench.score_asr(str(ref), str(hyp))
        r = rec["results"]
        self.assertEqual(r["missing_hyp"], 1)
        self.assertAlmostEqual(r["cer"]["rate"], 3 / 8)  # missing hypothesis scored as deletions
        self.assertIn("kana_cer", r)
        self.assertIn("per", r)
        self.assertTrue(rec["anomalies"])


if __name__ == "__main__":
    unittest.main()
