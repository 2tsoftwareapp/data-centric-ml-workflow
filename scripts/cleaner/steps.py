from __future__ import annotations

import re
import unicodedata

# Strip C0 control chars (except standard whitespace) and invisible zero-width chars.
_CONTROL_AND_ZERO_WIDTH_RE = re.compile(r"[\x00-\x08\x0e-\x1f\x7f\u00ad\u200b-\u200d\u2060\ufeff]")
_WHITESPACE_RE = re.compile(r"\s+")
_TOKEN_RE = re.compile(r"[^\W_]+", re.UNICODE)

# Order matters: phone must run before id_number, and domestic phone bounds exclude 12-digit CCCD.
PII_PATTERNS: tuple[tuple[str, re.Pattern[str], str], ...] = (
    (
        "email",
        re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"),
        "[EMAIL]",
    ),
    (
        "phone",
        re.compile(
            r"(?<!\d)(?:"
            r"(?:\(\+\d{1,3}\)|\+\d{1,3})[\s.-]?(?:0[\s.-]?)?\d(?:[\s.-]?\d){7,10}"
            r"|0[35789](?:[\s.-]?\d){8}"
            r"|02\d(?:[\s.-]?\d){8}"
            r")(?!\d)"
        ),
        "[PHONE]",
    ),
    (
        "id_number",
        re.compile(r"\b\d{9,12}\b"),
        "[ID]",
    ),
)


def normalize_text(text: str, *, apply_nfc: bool = True) -> tuple[str, bool]:
    nfc_changed = False
    if apply_nfc:
        normalized = unicodedata.normalize("NFC", text)
        nfc_changed = normalized != text
        text = normalized

    cleaned = _CONTROL_AND_ZERO_WIDTH_RE.sub("", text)
    cleaned = _WHITESPACE_RE.sub(" ", cleaned).strip()
    return cleaned, nfc_changed


def mask_pii(text: str) -> tuple[str, dict[str, int]]:
    counts: dict[str, int] = {}
    current = text
    for name, pattern, replacement in PII_PATTERNS:
        current, count = pattern.subn(replacement, current)
        if count:
            counts[name] = counts.get(name, 0) + count
    return current, counts


def _tokenize(text: str) -> list[str]:
    return [tok.lower() for tok in _TOKEN_RE.findall(text)]


def _shingles(tokens: list[str], normalized_text: str) -> frozenset[str]:
    if len(tokens) >= 2:
        bigrams = {f"{tokens[i]} {tokens[i + 1]}" for i in range(len(tokens) - 1)}
        return frozenset(set(tokens) | bigrams)
    if len(normalized_text) >= 3:
        return frozenset(
            normalized_text[i : i + 3] for i in range(len(normalized_text) - 2)
        )
    return frozenset(tokens)


class DuplicateFilter:
    """Deterministic prior-only exact and near-duplicate detector."""

    def __init__(self, near_dedup_threshold: float = 0.50) -> None:
        self.near_dedup_threshold = near_dedup_threshold
        self._seen_exact: set[str] = set()
        self._seen_shingles: list[frozenset[str]] = []

    def check_and_add(self, reply: str) -> str | None:
        tokens = _tokenize(reply)
        norm = " ".join(tokens)

        if norm in self._seen_exact:
            return "exact_duplicate"

        shingles = _shingles(tokens, norm)
        if shingles:
            for prev_shingles in self._seen_shingles:
                if not prev_shingles:
                    continue
                union_size = len(shingles | prev_shingles)
                if union_size and (len(shingles & prev_shingles) / union_size) >= self.near_dedup_threshold:
                    return "near_duplicate"

        self._seen_exact.add(norm)
        self._seen_shingles.append(shingles)
        return None
