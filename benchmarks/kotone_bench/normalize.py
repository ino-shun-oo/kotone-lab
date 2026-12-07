"""Japanese text normalization for error-rate scoring.

Rules (version NORMALIZER_VERSION):
  1. Unicode NFKC (full-width ASCII -> half-width, half-width kana -> full-width).
  2. casefold (Latin letters).
  3. Remove characters whose Unicode category is punctuation (P*), symbol (S*),
     separator/space (Z*) or control (Cc). The long-vowel mark "ー" (Lm) is kept.
  4. Optional kana folding: "hira" (katakana -> hiragana) or "kata" (hiragana -> katakana).

Numerals (漢数字 vs アラビア数字) and fillers are NOT rewritten: those policies are
corpus-specific and must be fixed in the experiment record.
"""

from __future__ import annotations

import unicodedata

NORMALIZER_VERSION = "kotone-norm-0.1"

_HIRA_START, _HIRA_END = 0x3041, 0x3096
_KATA_START, _KATA_END = 0x30A1, 0x30F6
_OFFSET = _KATA_START - _HIRA_START


def to_katakana(text: str) -> str:
    return "".join(chr(ord(c) + _OFFSET) if _HIRA_START <= ord(c) <= _HIRA_END else c for c in text)


def to_hiragana(text: str) -> str:
    return "".join(chr(ord(c) - _OFFSET) if _KATA_START <= ord(c) <= _KATA_END else c for c in text)


def _keep(ch: str) -> bool:
    cat = unicodedata.category(ch)
    return not (cat[0] in ("P", "S", "Z") or cat == "Cc")


def normalize_text(text: str, kana: str = "keep") -> str:
    if kana not in ("keep", "hira", "kata"):
        raise ValueError(f"kana must be keep/hira/kata, got {kana!r}")
    s = unicodedata.normalize("NFKC", text).casefold()
    s = "".join(ch for ch in s if _keep(ch))
    if kana == "hira":
        s = to_hiragana(s)
    elif kana == "kata":
        s = to_katakana(s)
    return s


def is_kana(ch: str) -> bool:
    o = ord(ch)
    return _HIRA_START <= o <= _HIRA_END or _KATA_START <= o <= 0x30FC


def non_kana_chars(text: str) -> list[str]:
    """Characters that are not kana (e.g. kanji). Kana CER is only valid on kana-only text."""
    return [c for c in text if not is_kana(c)]
