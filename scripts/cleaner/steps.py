from __future__ import annotations

import re
import unicodedata

from scripts.common.text import DEFAULT_NEAR_DUP_THRESHOLD, shingles, tokenize

# Strip C0 control chars (except standard whitespace) and invisible zero-width chars.
_CONTROL_AND_ZERO_WIDTH_RE = re.compile(r"[\x00-\x08\x0e-\x1f\x7f\u00ad\u200b-\u200d\u2060\ufeff]")
_WHITESPACE_RE = re.compile(r"\s+")
_NUM_TIME_RE = re.compile(r"^\d+(?:[hHgG:.,/-]\d*)*$")
_SENTENCE_END_RE = re.compile(r"[.!?…]+$")


def reply_skeleton(text: str) -> str:
    """Collapse numeric/time tokens and mid-sentence capitalized entities to detect slot-swapped template clones."""
    tokens = _WHITESPACE_RE.split(text.strip())
    out: list[str] = []
    at_sentence_start = True

    for raw_tok in tokens:
        if not raw_tok:
            continue
        # Separate leading/trailing punctuation while preserving inner dots (e.g. TP.HCM, 19h00).
        lead_match = re.match(r"^([^\w]*)(.*?)([^\w]*)$", raw_tok)
        assert lead_match is not None
        lead, core, trail = lead_match.groups()

        if core and _NUM_TIME_RE.match(core):
            mapped = f"{lead}<slot>{trail}"
        elif core and not at_sentence_start and core[0].isupper():
            mapped = f"{lead}<slot>{trail}"
        else:
            mapped = raw_tok.lower()

        if mapped == "<slot>" and out and out[-1] == "<slot>":
            pass
        else:
            out.append(mapped)

        at_sentence_start = bool(_SENTENCE_END_RE.search(trail or raw_tok))

    return " ".join(out)

# Order matters: labeled id_number runs before phone so `STK 0912345678` masks as `[ID]` not `[PHONE]`.
PII_PATTERNS: tuple[tuple[str, re.Pattern[str], str], ...] = (
    (
        "email",
        re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"),
        "[EMAIL]",
    ),
    (
        "id_number",
        re.compile(
            r"(?i)\b("
            r"(?:số\s+)?(?:cccd|cmnd|cmt|căn\s*cước(?:\s*công\s*dân)?|stk|tài\s*khoản)"
            r"(?:\s+số)?"
            r"|số\s+thẻ|thẻ\s+số"
            r")\s*[:#-]?\s*(?:\d{9,16}|\d{3,4}(?:[\s.-]\d{3,4}){2,3})(?!\d)"
        ),
        r"\1 [ID]",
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


class DuplicateFilter:
    """Deterministic prior-only exact, near-duplicate, and optional template-skeleton detector."""

    def __init__(
        self,
        near_dedup_threshold: float = DEFAULT_NEAR_DUP_THRESHOLD,
        *,
        dedup_skeleton: bool = False,
    ) -> None:
        self.near_dedup_threshold = near_dedup_threshold
        self.dedup_skeleton = dedup_skeleton
        self._seen_exact: set[str] = set()
        self._seen_shingles: list[frozenset[str]] = []
        self._seen_skeletons: set[str] = set()

    def check_and_add(self, reply: str) -> str | None:
        tokens = tokenize(reply)
        norm = " ".join(tokens)

        if norm and norm in self._seen_exact:
            return "exact_duplicate"

        skel = reply_skeleton(reply) if self.dedup_skeleton else ""
        if self.dedup_skeleton and skel and skel in self._seen_skeletons:
            return "template_duplicate"

        reply_shingles = shingles(tokens, norm)
        if reply_shingles:
            for prev_shingles in self._seen_shingles:
                if not prev_shingles:
                    continue
                union_size = len(reply_shingles | prev_shingles)
                similarity = (
                    len(reply_shingles & prev_shingles) / union_size if union_size else 0.0
                )
                if similarity > self.near_dedup_threshold:
                    return "near_duplicate"

        if norm:
            self._seen_exact.add(norm)
        if self.dedup_skeleton and skel:
            self._seen_skeletons.add(skel)
        self._seen_shingles.append(reply_shingles)
        return None
