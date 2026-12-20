"""Small text helpers shared by the backend modules."""
from __future__ import annotations

import re

_DIACRITICS = re.compile(r"[\u0610-\u061A\u064B-\u065F\u0670\u0640]")
_ARABIC = re.compile(r"[\u0600-\u06FF]")
_LETTER = re.compile(r"[^\W\d_]", re.UNICODE)


def norm_ar(text: str) -> str:
    """Arabic spelling normalisation used for retrieval (the corpus is partly hamza-stripped)."""
    text = _DIACRITICS.sub("", str(text))
    return re.sub("[أإآٱ]", "ا", text).replace("ى", "ي")


def detect_language(text: str) -> str:
    """'ar' if a fifth or more of the letters are Arabic, else 'en'."""
    letters = _LETTER.findall(text)
    if not letters:
        return "en"
    arabic = len(_ARABIC.findall(text))
    return "ar" if arabic / len(letters) >= 0.2 else "en"
