import math
import unittest

import tests  # noqa: F401  (path setup)
from kotone_bench import metrics as M
from kotone_bench.normalize import normalize_text, to_hiragana, to_katakana


class NormalizeTest(unittest.TestCase):
    def test_nfkc_punct_space(self):
        self.assertEqual(normalize_text("ＡＢＣ、こんにちは。 世界！"), "abcこんにちは世界")

    def test_long_vowel_kept(self):
        self.assertEqual(normalize_text("コーヒー"), "コーヒー")

    def test_halfwidth_kana(self):
        self.assertEqual(normalize_text("ｶﾀｶﾅ"), "カタカナ")

    def test_kana_fold(self):
        self.assertEqual(to_katakana("きょうは"), "キョウハ")
        self.assertEqual(to_hiragana("キョウハ"), "きょうは")
        self.assertEqual(normalize_text("きょうは、", kana="kata"), "キョウハ")

    def test_bad_kana_option(self):
        with self.assertRaises(ValueError):
            normalize_text("a", kana="x")


class EditDistanceTest(unittest.TestCase):
    def test_counts(self):
        e = M.align("abcd", "abxd")
        self.assertEqual((e.sub, e.dele, e.ins), (1, 0, 0))
        e = M.align("abcd", "abd")
        self.assertEqual((e.sub, e.dele, e.ins), (0, 1, 0))
        e = M.align("abd", "abcd")
        self.assertEqual((e.sub, e.dele, e.ins), (0, 0, 1))
        self.assertEqual(M.align("", "").rate, None)
        self.assertEqual(M.align("", "a").rate, math.inf)

    def test_known_distance(self):
        e = M.align("kitten", "sitting")
        self.assertEqual(e.errors, 3)

    def test_cer_corpus_aggregation(self):
        # corpus CER = sum edits / sum ref chars, not mean of per-utterance rates
        r = M.cer(["あいうえお", "か"], ["あいうえお", "き"])
        self.assertAlmostEqual(r.rate, 1 / 6)
        self.assertEqual(r.to_dict()["n_utts"], 2)

    def test_cer_normalized(self):
        self.assertEqual(M.cer(["今日は、晴れ。"], ["今日は晴れ"]).rate, 0.0)

    def test_cer_can_exceed_one(self):
        self.assertGreater(M.cer(["あ"], ["かきく"]).rate, 1.0)

    def test_wer_per(self):
        self.assertAlmostEqual(M.wer(["今日 は 晴れ"], ["今日 は 雨"]).rate, 1 / 3)
        self.assertAlmostEqual(M.per(["k o N n i ch i w a"], ["k o N n i ch i w a"]).rate, 0.0)
        self.assertAlmostEqual(M.per([["a", "i"]], [["a"]]).rate, 0.5)

    def test_kana_cer(self):
        r = M.kana_cer(["きょうは"], ["キョウワ"])
        self.assertAlmostEqual(r.rate, 1 / 4)
        self.assertFalse(r.warnings)
        r = M.kana_cer(["きょうは"], ["今日は"])
        self.assertTrue(r.warnings)

    def test_length_mismatch(self):
        with self.assertRaises(ValueError):
            M.cer(["a"], [])


class DetectionTest(unittest.TestCase):
    def test_prf1(self):
        d = M.prf1(8, 2, 2)
        self.assertAlmostEqual(d["precision"], 0.8)
        self.assertAlmostEqual(d["f1"], 0.8)
        self.assertIsNone(M.prf1(0, 0, 3)["precision"])
        self.assertIsNone(M.prf1(0, 0, 3)["f1"])

    def test_frames(self):
        self.assertEqual(M.segments_to_frames([(0.0, 0.03)], 0.05), [True, True, True, False, False])
        d = M.frame_prf1([(0.0, 1.0)], [(0.5, 1.5)], 2.0)
        self.assertAlmostEqual(d["precision"], 0.5)
        self.assertAlmostEqual(d["recall"], 0.5)

    def test_event(self):
        d = M.event_prf1([(1.0, 2.0), (3.0, 4.0)], [(1.1, 2.1), (3.5, 4.0)], collar=0.2)
        self.assertEqual((d["tp"], d["fp"], d["fn"]), (1, 1, 1))

    def test_endpoint(self):
        ref = [(1.0, 3.0), (4.0, 5.0), (6.0, 7.0)]
        hyp = [(1.0, 1.8), (2.0, 3.0), (4.0, 5.8)]  # early cut, late, miss
        d = M.endpoint_errors(ref, hyp, collar=0.2, late_tolerance=0.5)
        self.assertEqual((d["early_cut"], d["late"], d["miss"]), (1, 1, 1))
        self.assertAlmostEqual(d["early_cut_rate"], 1 / 3)


class EOUTest(unittest.TestCase):
    def test_eou(self):
        d = M.eou_errors([2.0, 5.0, 8.0], [(0.5, 1.2), (1.4, 2.3), (4.0, 5.1), (6.0, 6.5)])
        self.assertEqual((d["matched"], d["miss"], d["false_eou"]), (2, 1, 2))
        self.assertEqual([round(x, 3) for x in d["delays_s"]], [0.3, 0.1])


class PitchSpeedTest(unittest.TestCase):
    def test_pitch(self):
        ref = [0, 100, 100, 100, 0]
        est = [0, 100, 150, 101, 100]
        d = M.pitch_errors(ref, est)
        self.assertAlmostEqual(d["gpe"], 1 / 3)
        self.assertAlmostEqual(d["vde"], 1 / 5)
        self.assertGreater(d["fpe_cents"], 0)

    def test_max_abs_diff(self):
        self.assertAlmostEqual(M.max_abs_diff([1.0, 2.0], [1.0, 2.5]), 0.5)
        with self.assertRaises(ValueError):
            M.max_abs_diff([1.0], [])

    def test_percentile_nearest_rank(self):
        v = list(range(1, 101))
        self.assertEqual(M.percentile(v, 50), 50)
        self.assertEqual(M.percentile(v, 95), 95)
        self.assertEqual(M.percentile(v, 100), 100)
        self.assertEqual(M.percentile(v, 0), 1)

    def test_latency_summary_withholds_p99(self):
        self.assertIsNone(M.latency_summary([0.1] * 10)["p99"])
        self.assertIsNotNone(M.latency_summary([0.1] * 1000)["p99"])

    def test_rtf(self):
        self.assertAlmostEqual(M.rtf(1.0, 10.0), 0.1)
        with self.assertRaises(ValueError):
            M.rtf(1.0, 0)


if __name__ == "__main__":
    unittest.main()
