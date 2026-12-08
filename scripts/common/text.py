from __future__ import annotations

import re
import unicodedata

DEFAULT_NEAR_DUP_THRESHOLD = 0.50

_TOKEN_RE = re.compile(r"[^\W_]+", re.UNICODE)


def tokenize(text: str) -> list[str]:
    return [tok.lower() for tok in _TOKEN_RE.findall(text)]


def shingles(tokens: list[str], normalized_text: str) -> frozenset[str]:
    if len(tokens) >= 2:
        bigrams = {f"{tokens[i]} {tokens[i + 1]}" for i in range(len(tokens) - 1)}
        return frozenset(set(tokens) | bigrams)
    if len(normalized_text) >= 3:
        return frozenset(
            normalized_text[i : i + 3] for i in range(len(normalized_text) - 2)
        )
    return frozenset(tokens)


def strip_diacritics(text: str) -> str:
    """Remove Vietnamese tone and vowel marks (``đ`` becomes ``d``)."""
    decomposed = unicodedata.normalize("NFD", text)
    stripped = "".join(ch for ch in decomposed if unicodedata.category(ch) != "Mn")
    return stripped.replace("đ", "d").replace("Đ", "D")
