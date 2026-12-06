from __future__ import annotations

import re
import unicodedata
from collections.abc import Callable, Sequence

from .models import DimensionResult, Sample, ScorerConfig

DimensionScorer = Callable[[Sample, "CorpusIndex"], DimensionResult]

_TOKEN_RE = re.compile(r"[^\W_]+", re.UNICODE)
_REPEATED_PUNCT_RE = re.compile(r"([!?])\1{2,}|\.{4,}")
_REPEATED_CHAR_RE = re.compile(r"([^\W\d_])\1{3,}", re.IGNORECASE | re.UNICODE)
_URL_OR_HTML_RE = re.compile(r"(https?://\S+|www\.\S+|<[a-zA-Z][^>]*>)", re.IGNORECASE)
_LEETSPEAK_RE = re.compile(r"\b[a-z]+\d+[a-z]+\b", re.IGNORECASE)

_FILLER_REPLIES: frozenset[str] = frozenset(
    {
        "ok",
        "oke",
        "okie",
        "okela",
        "k",
        "kk",
        "ừ",
        "uh",
        "uhm",
        "ừm",
        "um",
        "ờ",
        "à",
        "ờm",
        "yes",
        "no",
        "nope",
        "yep",
        "idk",
        "hmm",
        "hmmm",
        "haha",
        "hihi",
        "hehe",
        "lol",
        "lmao",
        "bruh",
        "tùy",
        "sao cũng được",
    }
)

_STOPWORDS: frozenset[str] = frozenset(
    {
        "và",
        "là",
        "của",
        "có",
        "không",
        "cho",
        "với",
        "này",
        "kia",
        "thì",
        "mà",
        "để",
        "được",
        "các",
        "một",
        "những",
        "cái",
        "ở",
        "trong",
        "từ",
        "đến",
        "về",
        "ra",
        "vào",
        "đi",
        "lại",
        "rồi",
        "nữa",
        "nha",
        "nhé",
        "à",
        "ạ",
        "ơi",
        "nhỉ",
        "chứ",
        "the",
        "a",
        "an",
        "is",
        "are",
        "to",
        "of",
        "in",
        "on",
        "for",
        "and",
        "or",
        "it",
        "this",
        "that",
    }
)

_TEENCODE_TOKENS: frozenset[str] = frozenset(
    {
        "ko",
        "k0",
        "khum",
        "dc",
        "đc",
        "đk",
        "hk",
        "bik",
        "bík",
        "z",
        "zậy",
        "r",
        "ng",
        "mng",
        "ntn",
        "vs",
        "vl",
        "vcl",
        "j",
        "cx",
        "mik",
        "mk",
        "bn",
        "tks",
        "sr",
        "nc",
        "đag",
        "nhìu",
        "iu",
        "hem",
        "hông",
    }
)

_BRACKET_PAIRS: tuple[tuple[str, str], ...] = (("(", ")"), ("[", "]"), ("{", "}"), ("“", "”"))


def _clamp(value: float) -> float:
    return max(0.0, min(1.0, value))


def _tokenize(text: str) -> list[str]:
    return [tok.lower() for tok in _TOKEN_RE.findall(text)]


def _strip_diacritics(text: str) -> str:
    decomposed = unicodedata.normalize("NFD", text)
    stripped = "".join(ch for ch in decomposed if unicodedata.category(ch) != "Mn")
    return stripped.replace("đ", "d").replace("Đ", "D")


def _shingles(tokens: list[str], normalized_text: str) -> frozenset[str]:
    if len(tokens) >= 2:
        bigrams = {f"{tokens[i]} {tokens[i + 1]}" for i in range(len(tokens) - 1)}
        return frozenset(set(tokens) | bigrams)
    if len(normalized_text) >= 3:
        return frozenset(
            normalized_text[i : i + 3] for i in range(len(normalized_text) - 2)
        )
    return frozenset(tokens)


class CorpusIndex:
    """Precomputed batch index for deterministic prior-only duplicate detection."""

    def __init__(
        self,
        samples: Sequence[Sample],
        config: ScorerConfig | None = None,
        *,
        _normalized: list[str] | None = None,
        _shingle_sets: list[frozenset[str]] | None = None,
        _sample_positions: dict[int, int] | None = None,
        _current_pos: int | None = None,
    ) -> None:
        self.config = config if config is not None else ScorerConfig()
        if _normalized is not None and _shingle_sets is not None and _sample_positions is not None:
            self._normalized = _normalized
            self._shingle_sets = _shingle_sets
            self._sample_positions = _sample_positions
            self._current_pos = _current_pos
            return

        self._normalized = []
        self._shingle_sets = []
        self._sample_positions = {}
        self._current_pos = _current_pos

        for idx, sample in enumerate(samples):
            tokens = _tokenize(sample.reply)
            norm = " ".join(tokens)
            self._normalized.append(norm)
            self._shingle_sets.append(_shingles(tokens, norm))
            self._sample_positions.setdefault(id(sample), idx)

    def at(self, pos: int) -> CorpusIndex:
        return CorpusIndex(
            (),
            self.config,
            _normalized=self._normalized,
            _shingle_sets=self._shingle_sets,
            _sample_positions=self._sample_positions,
            _current_pos=pos,
        )

    def prior_duplicate_info(self, sample: Sample) -> tuple[bool, float]:
        """Compare sample only against prior indices 0..i-1 so first occurrences stay unique."""
        if self._current_pos is not None:
            pos = self._current_pos
            norm = self._normalized[pos]
            shingles = self._shingle_sets[pos]
        else:
            pos = self._sample_positions.get(id(sample), len(self._normalized))
            tokens = _tokenize(sample.reply)
            norm = " ".join(tokens)
            shingles = _shingles(tokens, norm)

        if pos <= 0:
            return False, 0.0

        max_jaccard = 0.0
        for prev in range(pos):
            if norm == self._normalized[prev]:
                return True, 1.0
            prev_shingles = self._shingle_sets[prev]
            if not shingles or not prev_shingles:
                continue
            union_size = len(shingles | prev_shingles)
            if union_size:
                sim = len(shingles & prev_shingles) / union_size
                if sim > max_jaccard:
                    max_jaccard = sim

        return False, max_jaccard


def score_relevance(sample: Sample, index: CorpusIndex) -> DimensionResult:
    reply_text = sample.reply.strip()
    if not reply_text:
        return DimensionResult("relevance", 0.0, "empty reply")

    reply_tokens = _tokenize(reply_text)
    normalized_filler = reply_text.lower().rstrip(" .!?…")
    if not reply_tokens or normalized_filler in _FILLER_REPLIES:
        return DimensionResult("relevance", 0.15, "trivial filler reply")

    query_text = f"{sample.context} {sample.question}".strip()
    query_tokens = _tokenize(query_text)
    if not query_tokens:
        score = 0.5 if len(reply_tokens) >= 2 else 0.15
        return DimensionResult("relevance", score, "missing context and question")

    query_content = {t for t in query_tokens if t not in _STOPWORDS} or set(query_tokens)
    reply_content = {t for t in reply_tokens if t not in _STOPWORDS} or set(reply_tokens)

    exact_overlap = query_content & reply_content
    query_folded = {_strip_diacritics(t) for t in query_content - exact_overlap}
    reply_folded = {_strip_diacritics(t) for t in reply_content - exact_overlap}
    folded_overlap = query_folded & reply_folded

    matched = len(exact_overlap) + 0.85 * len(folded_overlap)
    if matched == 0:
        return DimensionResult(
            "relevance",
            0.15,
            "low topical overlap with context/question",
        )

    recall = matched / len(query_content)
    precision = matched / len(reply_content)
    f1 = (2.0 * precision * recall) / (precision + recall)
    score = _clamp(0.35 + 1.3 * f1)
    reason = "low topical overlap with context/question" if score < 0.6 else None
    return DimensionResult("relevance", score, reason)


def _has_unclosed_delimiters(text: str) -> bool:
    for opener, closer in _BRACKET_PAIRS:
        if text.count(opener) != text.count(closer):
            return True
    if text.count('"') % 2 != 0:
        return True
    return False


def score_completeness(sample: Sample, index: CorpusIndex) -> DimensionResult:
    reply_text = sample.reply.strip()
    if not reply_text:
        return DimensionResult("completeness", 0.0, "empty reply")

    score = 1.0
    reasons: list[str] = []

    if not sample.question.strip():
        score -= 0.25 if sample.context.strip() else 0.35
        reasons.append("missing question")

    length = len(reply_text)
    min_chars = index.config.min_reply_chars
    max_chars = index.config.max_reply_chars

    if length < min_chars:
        score -= 0.6
        reasons.append(f"reply shorter than {min_chars} chars")
    elif length > max_chars:
        score -= 0.45
        reasons.append(f"reply longer than {max_chars} chars")

    if reply_text.endswith("...") or reply_text.endswith("…"):
        score -= 0.55
        reasons.append("truncated ending")
    elif reply_text[-1] in {",", ";", ":", "-", "—", "/", "("}:
        score -= 0.45
        reasons.append("unfinished ending")

    if _has_unclosed_delimiters(reply_text):
        score -= 0.35
        reasons.append("unclosed quotes or brackets")

    clamped = _clamp(score)
    reason = "; ".join(reasons) if clamped < 0.6 and reasons else None
    return DimensionResult("completeness", clamped, reason)


def score_uniqueness(sample: Sample, index: CorpusIndex) -> DimensionResult:
    is_exact, max_jaccard = index.prior_duplicate_info(sample)
    if is_exact:
        return DimensionResult("uniqueness", 0.0, "exact duplicate of prior sample")

    score = _clamp(1.0 - max_jaccard)
    reason = (
        f"near-duplicate of prior sample (similarity={max_jaccard:.2f})"
        if score < 0.6
        else None
    )
    return DimensionResult("uniqueness", score, reason)


def score_style(sample: Sample, index: CorpusIndex) -> DimensionResult:
    reply_text = sample.reply.strip()
    if not reply_text:
        return DimensionResult("style", 0.0, "empty reply")

    score = 1.0
    reasons: list[str] = []

    alpha_chars = [ch for ch in reply_text if ch.isalpha()]
    if len(alpha_chars) >= 6:
        upper_ratio = sum(1 for ch in alpha_chars if ch.isupper()) / len(alpha_chars)
        if upper_ratio >= 0.6:
            score -= 0.45
            reasons.append("excessive uppercase")

    if _REPEATED_PUNCT_RE.search(reply_text):
        score -= 0.35
        reasons.append("repeated punctuation spam")

    if _REPEATED_CHAR_RE.search(reply_text):
        score -= 0.3
        reasons.append("repeated character spam")

    if _URL_OR_HTML_RE.search(reply_text):
        score -= 0.45
        reasons.append("contains raw URL or HTML")

    if sample.tone != "teencode":
        tokens = _tokenize(reply_text)
        if tokens:
            teencode_hits = sum(
                1 for tok in tokens if tok in _TEENCODE_TOKENS or _LEETSPEAK_RE.fullmatch(tok)
            )
            if teencode_hits >= 3 or (teencode_hits >= 2 and teencode_hits / len(tokens) >= 0.25):
                score -= 0.35
                reasons.append("teencode spam")

    clamped = _clamp(score)
    reason = "; ".join(reasons) if clamped < 0.6 and reasons else None
    return DimensionResult("style", clamped, reason)


DIMENSION_SCORERS: dict[str, DimensionScorer] = {
    "relevance": score_relevance,
    "completeness": score_completeness,
    "uniqueness": score_uniqueness,
    "style": score_style,
}
