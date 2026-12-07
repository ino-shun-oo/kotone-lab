"""Japanese text normalisation and G2P (phonemes, kana, accent symbols).

G2P uses pyopenjtalk(-plus) when importable; otherwise `g2p_available()` is False
and callers should leave label fields null rather than invent labels.
Accent symbol scheme follows the jsut-label `e2e_symbol` convention:
    ^ start, $ end (declarative) / ? end (question), _ pause,
    # accent-phrase boundary, [ pitch rise, ] accent nucleus (pitch fall).
"""

from __future__ import annotations

import re
import unicodedata

try:  # pyopenjtalk-plus installs the `pyopenjtalk` module
    import pyopenjtalk  # type: ignore

    _G2P_ERR = None
except Exception as e:  # pragma: no cover - depends on environment
    pyopenjtalk = None
    _G2P_ERR = repr(e)

_PUNCT_MAP = str.maketrans({",": "、", ".": "。", "?": "？", "!": "！", "，": "、", "．": "。", "･": "・"})
_DROP = re.compile(r"[「」『』（）()\[\]【】〈〉《》\"'“”‘’…‥]")
_SPACE = re.compile(r"\s+")


def normalize(text: str) -> str:
    """NFKC, unify punctuation, drop brackets/quotes, remove spaces between Japanese chars."""
    t = unicodedata.normalize("NFKC", text)
    t = t.translate(_PUNCT_MAP)
    t = _DROP.sub("", t)
    t = _SPACE.sub(" ", t).strip()
    # remove spaces unless both neighbours are ASCII alphanumerics
    t = re.sub(r"(?<![A-Za-z0-9]) | (?![A-Za-z0-9])", "", t)
    t = re.sub(r"[、]{2,}", "、", t)
    t = re.sub(r"[。]{2,}", "。", t)
    return t


def g2p_available() -> bool:
    return pyopenjtalk is not None


def g2p_backend() -> str:
    if pyopenjtalk is None:
        return f"unavailable ({_G2P_ERR})"
    try:
        from importlib.metadata import version

        for name in ("pyopenjtalk-plus", "pyopenjtalk"):
            try:
                return f"{name} {version(name)}"
            except Exception:
                pass
    except Exception:
        pass
    return "pyopenjtalk (version unknown)"


def phonemes(text: str) -> str:
    """Space-separated OpenJTalk phonemes; pauses as 'pau'."""
    return pyopenjtalk.g2p(text, kana=False)


_V = "aiueo"
_ROWS = {  # consonant -> kana for a i u e o (None = not used)
    "": "アイウエオ", "k": "カキクケコ", "g": "ガギグゲゴ", "s": "サスィスセソ", "z": "ザズィズゼゾ",
    "t": "タティトゥテト", "d": "ダディドゥデド", "n": "ナニヌネノ", "h": "ハヒフヘホ", "b": "バビブベボ",
    "p": "パピプペポ", "m": "マミムメモ", "y": "ヤ イユイェヨ", "r": "ラリルレロ", "w": "ワウィウウェヲ",
    "f": "ファフィフフェフォ", "v": "ヴァヴィヴヴェヴォ", "sh": "シャシシュシェショ", "j": "ジャジジュジェジョ",
    "ch": "チャチチュチェチョ", "ts": "ツァツィツツェツォ",
    "ky": "キャキィキュキェキョ", "gy": "ギャギィギュギェギョ", "ny": "ニャニィニュニェニョ",
    "hy": "ヒャヒィヒュヒェヒョ", "by": "ビャビィビュビェビョ", "py": "ピャピィピュピェピョ",
    "my": "ミャミィミュミェミョ", "ry": "リャリィリュリェリョ", "ty": "テャティテュテェテョ",
    "dy": "デャディデュデェデョ", "kw": "クヮクィククェクォ", "gw": "グヮグィググェグォ",
}


def _split_row(row: str) -> list[str]:
    """Split a 5-mora row string into its 5 kana (small kana attach to the previous char)."""
    out: list[str] = []
    for c in row:
        if c in "ァィゥェォャュョヮ" and out:
            out[-1] += c
        elif c != " ":
            out.append(c)
    return out


_TABLE = {}
for _c, _row in _ROWS.items():
    _parts = _split_row(_row)
    if len(_parts) == 5:
        for _v, _k in zip(_V, _parts):
            _TABLE[(_c, _v)] = _k
_TABLE[("y", "i")] = "イ"
_TABLE[("s", "i")], _TABLE[("z", "i")] = "スィ", "ズィ"
_TABLE[("t", "u")], _TABLE[("d", "u")] = "トゥ", "ドゥ"


def phonemes_to_kana(ph: str) -> str:
    """Katakana from OpenJTalk phonemes (devoiced vowels as voiced). pau -> '、'."""
    out, cons = [], ""
    for p in ph.split():
        if p == "pau":
            out.append("、")
        elif p == "N":
            out.append("ン")
        elif p == "cl":
            out.append("ッ")
        elif p.lower() in _V:
            out.append(_TABLE.get((cons, p.lower()), "?"))
            cons = ""
            continue
        else:
            cons = p
            continue
        cons = ""
    return "".join(out)


def kana(text: str) -> str:
    """Katakana reading. pyopenjtalk returns Latin letters unread (e.g. 'Ｇ') while its
    phonemes do read them ('j i i'), so fall back to converting the phonemes."""
    k = pyopenjtalk.g2p(text, kana=True)
    if any(not ("゠" <= c <= "ヿ" or c in "、。？！") for c in k):
        return phonemes_to_kana(phonemes(text))
    return k


def _num(pattern: str, s: str) -> int:
    m = re.search(pattern, s)
    return -50 if m is None else int(m.group(1))


def prosody_symbols(text: str) -> str:
    """Phoneme sequence with accent/prosody marks from OpenJTalk full-context labels.

    Port of the widely used ESPnet `pyopenjtalk_g2p_prosody` algorithm
    (Kurihara et al., 2021, "Prosodic features control by symbols as input of
    sequence-to-sequence acoustic modeling for neural TTS").
    """
    # Third-party notice (Apache License 2.0, section 4):
    #   Derived from ESPnet, espnet2/text/phoneme_tokenizer.py `pyopenjtalk_g2p_prosody`
    #   https://github.com/espnet/espnet (checked at commit a7485f33bf87, 2026-12-07)
    #   Licensed under the Apache License, Version 2.0:
    #   http://www.apache.org/licenses/LICENSE-2.0
    #   ESPnet carries no copyright line or NOTICE file to retain.
    # Modified by the Kotone project: uses pyopenjtalk.extract_fullcontext directly,
    #   returns a space-joined string, and lowercases unvoiced vowels instead of
    #   offering drop_unvoiced_vowels; unmatched numeric fields read as -50 via _num().
    labels = pyopenjtalk.extract_fullcontext(text)
    out: list[str] = []
    n = len(labels)
    for i in range(n):
        lab = labels[i]
        p3 = re.search(r"\-(.*?)\+", lab).group(1)
        if p3 in "AEIOU":
            p3 = p3.lower()
        if p3 == "sil":
            if i == 0:
                out.append("^")
            elif i == n - 1:
                out.append("?" if _num(r"!(\d+)_", lab) == 1 else "$")
            continue
        if p3 == "pau":
            out.append("_")
            continue
        out.append(p3)
        a1 = _num(r"/A:([0-9\-]+)\+", lab)
        a2 = _num(r"\+(\d+)\+", lab)
        a3 = _num(r"\+(\d+)/", lab)
        f1 = _num(r"/F:(\d+)_", lab)
        a2_next = _num(r"\+(\d+)\+", labels[i + 1]) if i + 1 < n else -50
        if a3 == 1 and a2_next == 1 and p3 in "aeiouAEIOUNcl":
            out.append("#")
        elif a1 == 0 and a2_next == a2 + 1 and a2 != f1:
            out.append("]")
        elif a2 == 1 and a2_next == 2:
            out.append("[")
    return " ".join(out)


def phoneme_inventory() -> list[str]:
    """Fixed OpenJTalk phoneme inventory used for vocab files (order is stable)."""
    return [
        "pau", "a", "i", "u", "e", "o", "A", "I", "U", "E", "O", "N", "cl",
        "k", "ky", "g", "gy", "s", "sh", "z", "j", "t", "ts", "ty", "ch", "d", "dy",
        "n", "ny", "h", "hy", "f", "b", "by", "p", "py", "m", "my", "y", "r", "ry", "w", "v",
        # appended (order is append-only): rare OpenJTalk phonemes, e.g. クヮ
        "kw", "gw",
    ]
