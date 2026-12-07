"""合成データ生成（パイプライン検証用。実音声の認識性能を示すものではない）。

- 文：自作の語彙テンプレートとランダムなカタカナ無意味語（音素の網羅用）。
- 音声：pyopenjtalk-plus 同梱の HTS 音声（話者1名）で TTS し、48k→16k に変換。
  話速・音高をランダムに変える。単一話者の合成音声なので、話者・収録条件への汎化は検証できない。
- ラベル：音素は pyopenjtalk の g2p（TTS と同じフロントエンド）。VAD フレームラベルは
  クリーン音声のエネルギーから作る（10ms ホップ、フレーム数 = 1 + n//160）。

    python -m kotone_ml.synth --out .tmp/ml/synth_v1 --n train=4000 dev=300 test=300
"""

from __future__ import annotations

import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

SR = 16000
HOP = 160

NOUNS = ("わたし あなた ともだち せんせい がくせい いぬ ねこ とり さかな やま かわ うみ そら あめ ゆき かぜ はな き もり まち "
         "えき みち くるま でんしゃ ひこうき ふね いえ へや まど いす つくえ ほん しんぶん てがみ でんわ おんがく うた え しゃしん "
         "ごはん パン みず おちゃ コーヒー ぎゅうにゅう りんご みかん たまご にく やさい きょう あした きのう あさ ひる よる "
         "らいしゅう ことし じかん おかね しごと かいしゃ がっこう びょういん こうえん としょかん ぎんこう ゆうびんきょく "
         "にほん とうきょう おおさか きょうと ほっかいどう おきなわ コンピューター スマートフォン ロボット ニュース テレビ").split()
ADJ = ("おおきい ちいさい あたらしい ふるい たかい やすい ひくい ながい みじかい あつい さむい つめたい あたたかい "
       "おいしい たのしい かなしい うれしい いそがしい むずかしい やさしい はやい おそい あかるい くらい しずかな "
       "きれいな げんきな ゆうめいな べんりな たいせつな ふしぎな").split()
VERBS = ("いきます きます かえります たべます のみます みます ききます よみます かきます はなします かいます "
         "つくります あそびます はしります およぎます ねます おきます はたらきます べんきょうします まちます "
         "あいます わかります おもいます しっています ふっています さいています").split()
PARTS = "は が を に で と へ から まで も の".split()
TEMPLATES = [
    "{n}は{a}です", "{n}が{v}", "{n}を{v}", "{n}で{n}を{v}", "{n}と{n}に{v}",
    "{a}{n}が{v}", "{n}の{n}は{a}です", "{n}から{n}まで{v}", "きょうは{n}で{n}を{v}",
    "{n}は{n}より{a}です", "{n}、{n}、{n}を{v}", "{a}{n}を{v}か", "もし{n}が{a}なら{n}を{v}",
]
KATA = ("ア イ ウ エ オ カ キ ク ケ コ サ シ ス セ ソ タ チ ツ テ ト ナ ニ ヌ ネ ノ ハ ヒ フ ヘ ホ マ ミ ム メ モ ヤ ユ ヨ "
        "ラ リ ル レ ロ ワ ン ガ ギ グ ゲ ゴ ザ ジ ズ ゼ ゾ ダ デ ド バ ビ ブ ベ ボ パ ピ プ ペ ポ キャ キュ キョ シャ シュ ショ "
        "チャ チュ チョ ニャ ニュ ニョ ヒャ ヒュ ヒョ ミャ ミュ ミョ リャ リュ リョ ギャ ギュ ギョ ジャ ジュ ジョ ビャ ビュ ビョ "
        "ピャ ピュ ピョ ファ フィ フェ フォ ティ ディ デュ ヴァ ッ ー").split()


def make_text(rng: np.random.Generator) -> str:
    if rng.random() < 0.3:  # 無意味語（音素網羅）
        words = []
        for _ in range(rng.integers(1, 4)):
            w = "".join(rng.choice(KATA[:-2], rng.integers(2, 6)))
            if rng.random() < 0.3:
                w = w[:2] + rng.choice(["ッ", "ー"]) + w[2:]
            words.append(w)
        return "、".join(words)
    t = str(rng.choice(TEMPLATES))
    while "{" in t:
        i = t.index("{")
        k = t[i + 1]
        pool = {"n": NOUNS, "a": ADJ, "v": VERBS}[k]
        t = t[:i] + str(rng.choice(pool)) + t[i + 3:]
    return t


def _lowpass_taps(n: int = 127, cutoff: float = 7600.0, sr: float = 48000.0) -> np.ndarray:
    m = np.arange(n) - (n - 1) / 2
    h = 2 * cutoff / sr * np.sinc(2 * cutoff / sr * m) * np.blackman(n)
    return (h / h.sum()).astype(np.float64)


_TAPS = _lowpass_taps()


def to16k(x48: np.ndarray) -> np.ndarray:
    return np.convolve(x48, _TAPS, mode="same")[::3].astype(np.float32)


def vad_labels(x: np.ndarray, rel_db: float = 40.0, abs_db: float = -55.0, fill: int = 12, min_on: int = 3) -> np.ndarray:
    """クリーン音声のフレームエネルギー → 0/1（log_mel と同じフレーム中心）。"""
    pad = np.pad(x, (200, 200), mode="constant")
    n = 1 + len(x) // HOP
    idx = np.arange(400)[None, :] + HOP * np.arange(n)[:, None]
    idx = np.minimum(idx, len(pad) - 1)
    db = 10 * np.log10(np.mean(pad[idx].astype(np.float64) ** 2, axis=1) + 1e-12)
    y = (db > max(db.max() - rel_db, abs_db)).astype(np.uint8)
    # 短い無音（閉鎖音など）を埋め、短すぎる区間を除く
    on = np.flatnonzero(y)
    if on.size:
        for a, b in zip(on[:-1], on[1:]):
            if 1 < b - a <= fill:
                y[a:b] = 1
        d = np.diff(np.concatenate([[0], y, [0]]))
        for s, e in zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1)):
            if e - s < min_on:
                y[s:e] = 0
    return y


def tts_one(args: tuple[str, float, float]) -> tuple[np.ndarray, str]:
    import pyopenjtalk

    text, speed, tone = args
    x, sr = pyopenjtalk.tts(text, speed=speed, half_tone=tone)
    assert sr == 48000
    x = to16k(x / 32768.0)
    ph = pyopenjtalk.g2p(text)
    # 先頭・末尾の無音を 50ms 残してトリム（g2p は先頭末尾 pau を含まないため）
    y = vad_labels(x)
    on = np.flatnonzero(y)
    if on.size:
        s = max(0, on[0] * HOP - 800)
        e = min(len(x), on[-1] * HOP + 800)
        x = x[s:e]
    return x.astype(np.float32), ph


def generate(out: Path, split: str, n: int, seed: int, speed=(0.85, 1.25), tone=(-4.0, 4.0), banned: set[str] | None = None, workers: int = 6) -> dict:
    rng = np.random.default_rng(seed)
    texts, seen = [], set(banned or ())
    while len(texts) < n:
        t = make_text(rng)
        if t not in seen:
            seen.add(t)
            texts.append(t)
    jobs = [(t, float(rng.uniform(*speed)), float(rng.uniform(*tone))) for t in texts]
    with ProcessPoolExecutor(workers) as ex:
        res = list(ex.map(tts_one, jobs, chunksize=16))
    audio = [r[0] for r in res]
    lens = np.array([len(a) for a in audio], dtype=np.int64)
    out.mkdir(parents=True, exist_ok=True)
    np.save(out / f"{split}_audio.npy", np.concatenate(audio))
    np.save(out / f"{split}_lens.npy", lens)
    with open(out / f"{split}.jsonl", "w", encoding="utf-8", newline="\n") as f:
        for (t, sp, tn), (_, ph) in zip(jobs, res):
            f.write(json.dumps({"text": t, "phonemes": ph, "speed": round(sp, 3), "half_tone": round(tn, 2)}, ensure_ascii=False) + "\n")
    return {"split": split, "n": n, "hours": float(lens.sum() / SR / 3600), "seed": seed}


class SynthSet:
    """generate() の出力を読む。"""

    def __init__(self, root: Path, split: str):
        self.audio = np.load(root / f"{split}_audio.npy", mmap_mode="r")
        lens = np.load(root / f"{split}_lens.npy")
        self.off = np.concatenate([[0], np.cumsum(lens)])
        self.rows = [json.loads(line) for line in open(root / f"{split}.jsonl", encoding="utf-8")]

    def __len__(self):
        return len(self.rows)

    def wav(self, i: int) -> np.ndarray:
        return np.asarray(self.audio[self.off[i]: self.off[i + 1]], dtype=np.float32)


# ---- 雑音（非音声）合成 ----

def noise(n: int, rng: np.random.Generator) -> np.ndarray:
    kind = rng.choice(["white", "pink", "brown", "hum", "tones", "silence"], p=[0.2, 0.25, 0.15, 0.15, 0.15, 0.1])
    if kind == "silence":
        return (rng.standard_normal(n) * 1e-4).astype(np.float32)
    if kind == "hum":
        t = np.arange(n) / SR
        f0 = rng.choice([50.0, 60.0])
        x = sum(rng.uniform(0.2, 1) / k * np.sin(2 * np.pi * f0 * k * t + rng.uniform(0, 6)) for k in range(1, 8))
        x = x + 0.05 * rng.standard_normal(n)
    elif kind == "tones":  # 音楽的な定常音（非音声のハードネガティブ）
        t = np.arange(n) / SR
        x = np.zeros(n)
        for _ in range(rng.integers(1, 4)):
            f = rng.uniform(200, 2000)
            x += np.sin(2 * np.pi * f * t) * (0.5 + 0.5 * np.sin(2 * np.pi * rng.uniform(0.2, 2) * t))
    else:
        w = rng.standard_normal(n)
        if kind == "white":
            x = w
        else:
            spec = np.fft.rfft(w)
            f = np.arange(spec.size) + 1.0
            spec /= np.sqrt(f) if kind == "pink" else f
            x = np.fft.irfft(spec, n)
    x = x / (np.sqrt(np.mean(x**2)) + 1e-9)
    return x.astype(np.float32)


def mix_snr(speech: np.ndarray, nz: np.ndarray, snr_db: float, ref_rms: float) -> np.ndarray:
    return speech + nz * (ref_rms / (10 ** (snr_db / 20)))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", nargs="+", default=["train=4000", "dev=300", "test=300"])
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--workers", type=int, default=min(6, os.cpu_count() or 1))
    a = ap.parse_args()
    out = Path(a.out)
    stats, banned = [], set()
    # dev/test を先に作り、その文を train から除外する（文の重複なし）
    order = sorted((s.split("=") for s in a.n), key=lambda kv: kv[0] == "train")
    for i, (split, n) in enumerate(order):
        st = generate(out, split, int(n), a.seed * 100 + i, banned=banned, workers=a.workers)
        banned |= {json.loads(line)["text"] for line in open(out / f"{split}.jsonl", encoding="utf-8")}
        stats.append(st)
        print(st, flush=True)
    # 条件をずらしたテスト（話速・音高が学習範囲外）
    st = generate(out, "test_shift", 300, a.seed * 100 + 50, speed=(1.3, 1.45), tone=(-7, -5), banned=banned, workers=a.workers)
    stats.append(st)
    print(st)
    (out / "stats.json").write_text(json.dumps(stats, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
