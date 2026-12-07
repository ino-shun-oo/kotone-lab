"""The runtime tests carry their own copy of the synthetic-signal generator and metrics
(tests/runtime/_support.py) so the runtime repository can be tested alone. While both live in
one tree, check that the copy still matches the benchmark toolkit."""

import inspect
import unittest

import tests  # noqa: F401  (sys.path setup)
from kotone_bench import metrics, synth

try:
    from tests.runtime import _support
except ImportError:  # runtime tests not present in this repository
    _support = None


@unittest.skipIf(_support is None, "tests/runtime not present")
class RuntimeSupportParityTest(unittest.TestCase):
    def test_same_source(self):
        for mod, names in ((synth, ["Utterance", "_gauss_noise", "make_utterance", "make_corpus",
                                     "write_wav", "read_wav"]),
                           (metrics, ["prf1", "segments_to_frames", "frame_prf1", "pitch_errors"])):
            for n in names:
                self.assertEqual(inspect.getsource(getattr(mod, n)), inspect.getsource(getattr(_support, n)), n)
        self.assertEqual((synth.SR, synth.F0_HOP), (_support.SR, _support.F0_HOP))

    def test_same_signals(self):
        for a, b in zip(synth.make_corpus(3, seed=1), _support.make_corpus(3, seed=1)):
            self.assertEqual(a.samples.tobytes(), b.samples.tobytes())
            self.assertEqual((a.segments, a.f0), (b.segments, b.f0))


if __name__ == "__main__":
    unittest.main()
