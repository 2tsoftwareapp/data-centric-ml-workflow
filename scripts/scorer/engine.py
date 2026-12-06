from __future__ import annotations

from collections import Counter
from collections.abc import Sequence

from .dimensions import DIMENSION_SCORERS, CorpusIndex
from .models import QualityReport, Sample, ScoredSample, ScorerConfig


def score_samples(
    samples: Sequence[Sample],
    config: ScorerConfig | None = None,
) -> tuple[list[ScoredSample], QualityReport]:
    cfg = config if config is not None else ScorerConfig()
    total_weight = sum(cfg.weights.values())
    norm_weights = {dim: weight / total_weight for dim, weight in cfg.weights.items()}

    index = CorpusIndex(samples, cfg)
    scored: list[ScoredSample] = []
    reason_counts: Counter[str] = Counter()
    dimension_totals: dict[str, float] = {dim: 0.0 for dim in norm_weights}

    for pos, sample in enumerate(samples):
        indexed = index.at(pos)
        results = {
            dim: DIMENSION_SCORERS[dim](sample, indexed)
            for dim in norm_weights
        }
        dim_scores = {dim: res.score for dim, res in results.items()}
        for dim, score in dim_scores.items():
            dimension_totals[dim] += score

        composite = sum(dim_scores[dim] * weight for dim, weight in norm_weights.items())
        reject_reasons: list[str] = []
        reason_categories: list[str] = []

        for dim, floor in cfg.dimension_floors.items():
            if dim in results and results[dim].score < floor:
                detail = f" ({results[dim].reason})" if results[dim].reason else ""
                reject_reasons.append(
                    f"{dim} below floor ({results[dim].score:.4f} < {floor:.4f}){detail}"
                )
                reason_categories.append(f"{dim}_below_floor")

        if composite < cfg.threshold:
            reject_reasons.append(
                f"composite score below threshold ({composite:.4f} < {cfg.threshold:.4f})"
            )
            reason_categories.append("composite_below_threshold")
            for dim, res in results.items():
                if res.reason:
                    reject_reasons.append(f"{dim}: {res.reason}")
                    base_reason = res.reason.split(" (similarity=")[0]
                    reason_categories.append(f"{dim}: {base_reason}")

        kept = len(reject_reasons) == 0
        if not kept:
            for category in reason_categories:
                reason_counts[category] += 1

        scored.append(
            ScoredSample(
                sample=sample,
                dimensions=dim_scores,
                composite_score=composite,
                kept=kept,
                reject_reasons=tuple(reject_reasons),
            )
        )

    total = len(scored)
    kept_count = sum(1 for item in scored if item.kept)
    rejected_count = total - kept_count

    if total > 0:
        composites = [item.composite_score for item in scored]
        mean_score = sum(composites) / total
        min_score = min(composites)
        max_score = max(composites)
        reject_rate = rejected_count / total
        dimension_means = {dim: total_val / total for dim, total_val in dimension_totals.items()}
    else:
        mean_score = 0.0
        min_score = 0.0
        max_score = 0.0
        reject_rate = 0.0
        dimension_means = {dim: 0.0 for dim in norm_weights}

    report = QualityReport(
        total=total,
        kept=kept_count,
        rejected=rejected_count,
        reject_rate=reject_rate,
        threshold=cfg.threshold,
        mean_score=mean_score,
        min_score=min_score,
        max_score=max_score,
        dimension_means=dimension_means,
        reject_reason_counts=dict(reason_counts),
    )
    return scored, report
