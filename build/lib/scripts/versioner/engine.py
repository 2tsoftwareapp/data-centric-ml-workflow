from __future__ import annotations

import hashlib
import json
import random
import re
import unicodedata
from collections import Counter, defaultdict
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from .models import SplitConfig, SplitResult, VersionManifest

_WHITESPACE_RE = re.compile(r"\s+")


def normalize_reply(record: dict[str, Any]) -> str:
    raw = record.get("reply")
    if raw is None:
        raw = record.get("output") or record.get("response") or ""
    text = unicodedata.normalize("NFC", str(raw))
    return _WHITESPACE_RE.sub(" ", text).strip().lower()


def _extract_id(record: dict[str, Any]) -> str:
    raw = record.get("id")
    if raw is None:
        return ""
    return str(raw).strip()


def _stratum_key(record: dict[str, Any], field: str) -> str:
    value = record.get(field)
    if value is None:
        return "__missing__"
    cleaned = str(value).strip()
    return cleaned if cleaned else "__missing__"


def _allocate_counts(total: int, ratios: Sequence[float]) -> list[int]:
    """Allocate integer counts summing to `total` via largest-remainder method."""
    if total == 0:
        return [0] * len(ratios)

    exact = [total * r for r in ratios]
    floors = [int(x) for x in exact]
    remainder = total - sum(floors)

    if remainder > 0:
        # Tie-break deterministically by index (train -> val -> test).
        order = sorted(
            range(len(ratios)),
            key=lambda idx: (exact[idx] - floors[idx], -idx),
            reverse=True,
        )
        for idx in order[:remainder]:
            floors[idx] += 1

    return floors


def _assert_zero_leakage(
    train: Sequence[dict[str, Any]],
    val: Sequence[dict[str, Any]],
    test: Sequence[dict[str, Any]],
) -> None:
    splits = (("train", train), ("val", val), ("test", test))

    id_sets: dict[str, set[str]] = {}
    reply_sets: dict[str, set[str]] = {}
    for name, items in splits:
        id_sets[name] = {rid for rec in items if (rid := _extract_id(rec))}
        reply_sets[name] = {rep for rec in items if (rep := normalize_reply(rec))}

    pairs = (("train", "val"), ("train", "test"), ("val", "test"))
    for left, right in pairs:
        leaked_ids = id_sets[left] & id_sets[right]
        if leaked_ids:
            sample = sorted(leaked_ids)[:5]
            raise ValueError(
                f"ID leakage detected between {left} and {right}: "
                f"{len(leaked_ids)} overlapping id(s), e.g. {sample}"
            )
        leaked_replies = reply_sets[left] & reply_sets[right]
        if leaked_replies:
            sample = sorted(leaked_replies)[:3]
            raise ValueError(
                f"Reply leakage detected between {left} and {right}: "
                f"{len(leaked_replies)} overlapping normalized reply(s), e.g. {sample}"
            )


def split_dataset(
    records: Sequence[dict[str, Any]],
    config: SplitConfig,
    frozen_test_records: Sequence[dict[str, Any]] | None = None,
) -> SplitResult:
    if not records:
        raise ValueError("records must be non-empty")

    rng = random.Random(config.seed)

    if frozen_test_records is not None:
        test_split = [dict(rec) for rec in frozen_test_records]
        frozen_ids = {rid for rec in test_split if (rid := _extract_id(rec))}
        frozen_replies = {rep for rec in test_split if (rep := normalize_reply(rec))}

        remaining: list[dict[str, Any]] = []
        for rec in records:
            rid = _extract_id(rec)
            rep = normalize_reply(rec)
            if (rid and rid in frozen_ids) or (rep and rep in frozen_replies):
                continue
            remaining.append(dict(rec))

        grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for rec in remaining:
            grouped[_stratum_key(rec, config.stratify_by)].append(rec)

        denom = config.train_ratio + config.val_ratio
        train_share = config.train_ratio / denom
        val_share = config.val_ratio / denom

        train_split: list[dict[str, Any]] = []
        val_split: list[dict[str, Any]] = []

        for key in sorted(grouped):
            bucket = grouped[key]
            rng.shuffle(bucket)
            n_train, n_val = _allocate_counts(len(bucket), (train_share, val_share))
            train_split.extend(bucket[:n_train])
            val_split.extend(bucket[n_train : n_train + n_val])

        rng.shuffle(train_split)
        rng.shuffle(val_split)
        _assert_zero_leakage(train_split, val_split, test_split)

        return SplitResult(
            train=train_split,
            val=val_split,
            test=test_split,
            frozen_test_preserved=True,
        )

    grouped = defaultdict(list)
    for rec in records:
        grouped[_stratum_key(rec, config.stratify_by)].append(dict(rec))

    train_split = []
    val_split = []
    test_split = []

    ratios = (config.train_ratio, config.val_ratio, config.test_ratio)
    for key in sorted(grouped):
        bucket = grouped[key]
        rng.shuffle(bucket)
        n_train, n_val, n_test = _allocate_counts(len(bucket), ratios)
        train_split.extend(bucket[:n_train])
        val_split.extend(bucket[n_train : n_train + n_val])
        test_split.extend(bucket[n_train + n_val : n_train + n_val + n_test])

    rng.shuffle(train_split)
    rng.shuffle(val_split)
    rng.shuffle(test_split)
    _assert_zero_leakage(train_split, val_split, test_split)

    return SplitResult(
        train=train_split,
        val=val_split,
        test=test_split,
        frozen_test_preserved=False,
    )


def compute_records_sha256(records: Sequence[dict[str, Any]]) -> str:
    hasher = hashlib.sha256()
    for rec in records:
        line = json.dumps(rec, sort_keys=True, ensure_ascii=False) + "\n"
        hasher.update(line.encode("utf-8"))
    return hasher.hexdigest()


def compute_file_sha256(path: Path | str) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def compute_tone_distribution(
    records: Sequence[dict[str, Any]],
    field: str = "tone",
) -> dict[str, int]:
    counts = Counter(_stratum_key(rec, field) for rec in records)
    return {key: counts[key] for key in sorted(counts)}


def changelog_has_version(changelog_path: Path | str, version: str) -> bool:
    path = Path(changelog_path)
    if not path.exists():
        return False
    existing = path.read_text(encoding="utf-8")
    pattern = re.compile(rf"^##\s+v{re.escape(version)}(?:\s|$)", re.MULTILINE)
    return pattern.search(existing) is not None


def append_changelog(changelog_path: Path | str, manifest: VersionManifest) -> None:
    path = Path(changelog_path)
    if changelog_has_version(path, manifest.version):
        raise ValueError(
            f"Version v{manifest.version} already exists in {path}; "
            "dataset versions are immutable."
        )

    path.parent.mkdir(parents=True, exist_ok=True)
    existing = path.read_text(encoding="utf-8") if path.exists() else ""

    lines = [
        f"## v{manifest.version}",
        "",
        f"- **Note**: {manifest.note or 'N/A'}",
        f"- **Source**: `{manifest.source_path}` (sha256: `{manifest.source_sha256}`)",
        f"- **Stratify by**: `{manifest.stratify_by}` | **Seed**: `{manifest.seed}`",
        f"- **Frozen test preserved**: `{'yes' if manifest.frozen_test_preserved else 'no'}`",
        (
            f"- **Counts**: total={manifest.counts.get('total', 0)}, "
            f"train={manifest.counts.get('train', 0)}, "
            f"val={manifest.counts.get('val', 0)}, "
            f"test={manifest.counts.get('test', 0)}"
        ),
        "- **Split SHA-256**:",
        f"  - `train.jsonl`: `{manifest.split_sha256.get('train', '')}`",
        f"  - `val.jsonl`: `{manifest.split_sha256.get('val', '')}`",
        f"  - `test.jsonl`: `{manifest.split_sha256.get('test', '')}`",
    ]
    if manifest.tone_distribution:
        lines.append("- **Tone distribution**:")
        for split_name in ("train", "val", "test"):
            dist = manifest.tone_distribution.get(split_name)
            if dist is not None:
                dist_str = ", ".join(f"{k}={v}" for k, v in sorted(dist.items()))
                lines.append(f"  - `{split_name}`: {dist_str}")
    lines.append("")
    entry = "\n".join(lines)

    if not existing.strip():
        content = "# Dataset Changelog\n\n" + entry
    elif existing.endswith("\n\n"):
        content = existing + entry
    elif existing.endswith("\n"):
        content = existing + "\n" + entry
    else:
        content = existing + "\n\n" + entry

    path.write_text(content, encoding="utf-8")
