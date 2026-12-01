"""Paired comparisons of two conditions, with their exclusion counts (spec 9)."""

import pandas as pd

from nep_eval.analysis.bootstrap import paired_bootstrap, present_labels
from nep_eval.analysis.pairing import exact_context_ids, paired_frames
from nep_eval.analysis.specs import MetricSpec
from nep_eval.config import ComparisonConfig

COMPARISON_COLUMNS = [
    "comparison", "arm_a", "arm_b", "context_match", "metric", "estimate_diff", "lower",
    "upper", "n_undefined", "status", "reason", "n_base", "n_common_eligible",
    "n_excluded_exact_filter", "n_excluded_not_valid_a", "n_excluded_not_valid_b",
    "n_excluded_ineligible",
    "n_clusters", "note",
]


# Spec 9 asks reports to state this dilution for up-to comparisons.
UP_TO_NOTE = ("up-to comparison: early anchors receive identical prompts in both arms, "
              "which dilutes the difference")


def comparison_arms(
    conditions: dict[str, pd.DataFrame], comparison: ComparisonConfig
) -> tuple[pd.DataFrame, pd.DataFrame, int]:
    """Returns the two arms of one comparison, after the context filter.

    Args:
        conditions: The examples table of each condition, keyed by condition_id.
        comparison: The comparison.

    Returns:
        (a, b, n_excluded_exact_filter). An "up_to" comparison keeps every
        row. An "exact" comparison keeps only the IDs whose used context
        equals the cap in both arms.

    Raises:
        ValueError: If the comparison names an unknown condition or context_match.
    """
    for arm in (comparison.arm_a, comparison.arm_b):
        if arm not in conditions:
            raise ValueError(f"comparison {comparison.name!r} names unknown condition {arm!r}")
    a, b = conditions[comparison.arm_a], conditions[comparison.arm_b]
    if comparison.context_match == "exact":
        # Exactly-k comparisons keep only IDs whose context equals the cap in both arms.
        keep = sorted(exact_context_ids(a, b))
        a = a[a["example_id"].isin(keep).to_numpy(dtype=bool)]
        b = b[b["example_id"].isin(keep).to_numpy(dtype=bool)]
    elif comparison.context_match != "up_to":
        raise ValueError(f"unknown context_match {comparison.context_match!r}")
    # Both arms share one schedule, so the filter removes the same rows from each.
    n_excluded_exact_filter = len(conditions[comparison.arm_a]) - len(a)
    return a, b, n_excluded_exact_filter


def comparison_table(
    conditions: dict[str, pd.DataFrame],
    comparisons: list[ComparisonConfig],
    specs: list[MetricSpec],
    cluster_unit: str,
    resamples: list[list[str]],
    confidence: float,
    max_undefined_share: float,
    n_clusters: int,
) -> pd.DataFrame:
    """Computes one row per comparison and pooled metric: the paired difference a - b.

    Args:
        conditions: The examples table of each condition, keyed by condition_id.
        comparisons: The comparisons to compute.
        specs: The metric groups to compare.
        cluster_unit: The cluster column, e.g. "developer_id".
        resamples: The shared resamples, drawn from the whole schedule.
        confidence: Interval confidence level, e.g. 0.95.
        max_undefined_share: Largest allowed share of undefined replicates.
        n_clusters: The number of clusters in the shared schedule, reported in each row.

    Returns:
        A table with the COMPARISON_COLUMNS: the difference and its interval,
        and the base and common eligible populations with every exclusion count.

    Raises:
        ValueError: If a comparison names an unknown condition or context_match.
    """
    comparison_rows: list[dict] = []
    for comparison in comparisons:
        a, b, n_excluded_exact_filter = comparison_arms(conditions, comparison)
        comparison_resamples = present_labels(resamples, a, cluster_unit)
        for spec in specs:
            # n_base is the spec's base population (shared IDs, or IDs valid in
            # both arms). The common eligible population (spec 9) is the
            # metric's own n_eligible on that base, e.g. non-censored rows for
            # em_h2 or rows with |R| = 0 for fir.
            base_a, base_b = paired_frames(a, b, spec.population)
            full_a, full_b = spec.fn(base_a), spec.fn(base_b)
            # Rows of the filtered schedule that are not valid in each arm. A row
            # invalid in both arms is counted in both, so the two can overlap.
            # Only a "valid" spec removes such rows from its base.
            not_valid_a = not_valid_b = 0
            if spec.population == "valid":
                not_valid_a = len(a) - int(a["is_valid"].to_numpy(dtype=bool).sum())
                not_valid_b = len(b) - int(b["is_valid"].to_numpy(dtype=bool).sum())
            intervals = paired_bootstrap(a, b, cluster_unit, spec, comparison_resamples,
                                         confidence, max_undefined_share)
            for name, interval in intervals.items():
                n_common_eligible = full_a[name].n_eligible
                # Eligibility depends only on references and on validity in
                # both arms, so it must be the same on both paired frames.
                assert full_b[name].n_eligible == n_common_eligible, (
                    f"{comparison.name} {name}: arms differ in eligible rows "
                    f"({n_common_eligible} vs {full_b[name].n_eligible})"
                )
                comparison_rows.append({
                    "comparison": comparison.name, "arm_a": comparison.arm_a,
                    "arm_b": comparison.arm_b, "context_match": comparison.context_match,
                    "metric": name, "estimate_diff": interval.estimate,
                    "lower": interval.lower, "upper": interval.upper,
                    "n_undefined": interval.n_undefined, "status": interval.status,
                    "reason": interval.reason, "n_base": len(base_a),
                    "n_common_eligible": n_common_eligible,
                    "n_excluded_exact_filter": n_excluded_exact_filter,
                    "n_excluded_not_valid_a": not_valid_a,
                    "n_excluded_not_valid_b": not_valid_b,
                    # Base rows the metric's own eligibility rule excludes (e.g. censored rows).
                    "n_excluded_ineligible": len(base_a) - n_common_eligible,
                    # The number of resampled clusters in the whole schedule.
                    "n_clusters": n_clusters,
                    "note": UP_TO_NOTE if comparison.context_match == "up_to" else "",
                })
    return pd.DataFrame(comparison_rows, columns=COMPARISON_COLUMNS)
