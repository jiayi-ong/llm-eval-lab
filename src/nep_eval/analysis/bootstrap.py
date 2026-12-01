"""Analysis stage (spec 9): pooled metric specs, cluster bootstrap and paired comparisons.

Every interval here is a percentile interval from a cluster bootstrap. In each
replicate, all rows of each drawn cluster are included (with multiplicity) and
the pooled metric is recomputed from summed counts, as the "Analysis" paragraph
of docs/project-context.md requires. Correlated anchors of one developer (or
trajectory) therefore always move together.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from nep_eval.analysis.pairing import paired_frames
from nep_eval.analysis.specs import MetricSpec


@dataclass(frozen=True)
class Interval:
    """A point estimate with its bootstrap percentile interval.

    Attributes:
        estimate: The full-sample pooled value (or difference), or None.
        lower: Lower percentile bound, or None when unavailable.
        upper: Upper percentile bound, or None when unavailable.
        n_replicates: Number of bootstrap replicates drawn.
        n_undefined: Number of replicates whose value was undefined and dropped.
        status: "ok" or "unavailable".
        reason: Why the interval is unavailable, or None when status is "ok".
    """

    estimate: float | None
    lower: float | None
    upper: float | None
    n_replicates: int
    n_undefined: int
    status: str
    reason: str | None


def draw_resamples(clusters: list[str], n_replicates: int, seed: int) -> list[list[str]]:
    """Draws cluster resamples with replacement from a seeded generator.

    The unique labels are sorted first, so the draws depend only on the set
    of clusters and the seed, not on row order. Each resample has as many
    labels as there are unique clusters.
    """
    labels = sorted(set(clusters))
    rng = np.random.default_rng(seed)
    resamples: list[list[str]] = []
    for _ in range(n_replicates):
        drawn = rng.choice(labels, size=len(labels), replace=True)
        resamples.append([str(label) for label in drawn])
    return resamples


def check_clusters(frame: pd.DataFrame, cluster_unit: str) -> None:
    """Raises ValueError if any row has a null cluster label (spec 9)."""
    if frame[cluster_unit].isna().any():
        raise ValueError(
            f"cluster_unit '{cluster_unit}' has null values; choose another cluster unit"
        )


def _cluster_positions(
    frame: pd.DataFrame, cluster_unit: str, labels: set[str]
) -> dict[str, np.ndarray]:
    """Returns the row positions of each cluster label in the frame.

    A label in `labels` with no rows in this frame gets an empty array. This
    happens in a paired "valid" comparison when all of a cluster's rows are
    invalid in one arm: the cluster is still drawn, but adds no rows.
    """
    positions = {label: np.array([], dtype=np.int64) for label in labels}
    for label, rows in frame.groupby(cluster_unit).indices.items():
        positions[str(label)] = rows
    return positions


def _replicate(
    frame: pd.DataFrame, positions: dict[str, np.ndarray], resample: list[str]
) -> pd.DataFrame:
    """Builds one replicate frame: the rows of each drawn cluster, with multiplicity."""
    unknown = sorted(set(resample) - set(positions))
    if unknown:
        raise ValueError(f"resample has labels that are not clusters of the frame: {unknown[:5]}")
    parts = [positions[label] for label in resample]
    if not parts:
        # An empty resample (see present_labels) is a replicate with no rows,
        # so every pooled metric is undefined for it.
        return frame.iloc[[]]
    return frame.iloc[np.concatenate(parts)]


def _interval(
    estimate: float | None,
    estimate_reason: str | None,
    replicate_values: list[float | None],
    confidence: float,
    max_undefined_share: float,
) -> Interval:
    """Turns an estimate and its replicate values into an Interval.

    Undefined (None) replicates are dropped and counted. If their share
    exceeds max_undefined_share the interval is unavailable; otherwise the
    bounds are np.quantile of the defined values at (1-c)/2 and 1-(1-c)/2
    with numpy's default linear method.
    """
    n_replicates = len(replicate_values)
    assert n_replicates > 0, "no bootstrap resamples given"
    defined = [v for v in replicate_values if v is not None]
    n_undefined = n_replicates - len(defined)
    share = n_undefined / n_replicates
    if estimate is None:
        return Interval(None, None, None, n_replicates, n_undefined, "unavailable", estimate_reason)
    if share > max_undefined_share:
        reason = f"undefined replicate share {share:.3f} exceeds {max_undefined_share}"
        return Interval(estimate, None, None, n_replicates, n_undefined, "unavailable", reason)
    if not defined:
        return Interval(estimate, None, None, n_replicates, n_undefined, "unavailable",
                        "no defined replicates")
    alpha = 1 - confidence
    lower, upper = np.quantile(defined, [alpha / 2, 1 - alpha / 2])
    return Interval(estimate, float(lower), float(upper), n_replicates, n_undefined, "ok", None)


def cluster_bootstrap(
    examples: pd.DataFrame,
    cluster_unit: str,
    spec: MetricSpec,
    resamples: list[list[str]],
    confidence: float,
    max_undefined_share: float,
) -> dict[str, Interval]:
    """Bootstraps every metric of one spec for a single condition.

    The spec's pooled function selects its own eligible rows, so the whole
    examples table is resampled.

    Args:
        examples: The examples table of one condition.
        cluster_unit: The cluster column, e.g. "developer_id".
        spec: The metric group to compute.
        resamples: Lists of cluster labels, one list per replicate.
        confidence: Interval confidence level, e.g. 0.95.
        max_undefined_share: Largest allowed share of undefined replicates.

    Returns:
        {metric name: Interval}, keyed by the names the pooled function returns.

    Raises:
        ValueError: On a null cluster label or a resample label not in the frame.
    """
    check_clusters(examples, cluster_unit)
    labels = set(examples[cluster_unit].astype(str))
    positions = _cluster_positions(examples, cluster_unit, labels)

    full = spec.fn(examples)
    replicate_values: dict[str, list[float | None]] = {name: [] for name in full}
    for resample in resamples:
        pooled = spec.fn(_replicate(examples, positions, resample))
        for name in full:
            replicate_values[name].append(pooled[name].value)

    return {
        name: _interval(full[name].value, full[name].reason, replicate_values[name],
                        confidence, max_undefined_share)
        for name in full
    }


def paired_bootstrap(
    a: pd.DataFrame,
    b: pd.DataFrame,
    cluster_unit: str,
    spec: MetricSpec,
    resamples: list[list[str]],
    confidence: float,
    max_undefined_share: float,
) -> dict[str, Interval]:
    """Bootstraps the difference a - b of every metric of one spec.

    Both arms are restricted to their common population for the spec and use
    the same resample in each replicate, so the difference is paired (spec 9).
    A replicate is undefined if either arm's value is undefined.

    Args:
        a: Examples table of arm a.
        b: Examples table of arm b.
        cluster_unit: The cluster column, e.g. "developer_id".
        spec: The metric group to compare.
        resamples: Lists of cluster labels, one list per replicate.
        confidence: Interval confidence level, e.g. 0.95.
        max_undefined_share: Largest allowed share of undefined replicates.

    Returns:
        {metric name: Interval of a - b}.

    Raises:
        ValueError: On a schedule mismatch, a null cluster label, or a
            resample label that is not a cluster of the schedule.
    """
    check_clusters(a, cluster_unit)
    check_clusters(b, cluster_unit)
    scheduled_a, scheduled_b = paired_frames(a, b, "scheduled")
    assert (scheduled_a[cluster_unit].to_numpy() == scheduled_b[cluster_unit].to_numpy()).all(), (
        f"arms disagree on '{cluster_unit}' for some example_id"
    )
    # Labels come from the whole schedule, so a cluster with no eligible rows
    # is still a valid draw that adds no rows.
    labels = set(scheduled_a[cluster_unit].astype(str))

    frame_a, frame_b = paired_frames(a, b, spec.population)
    positions_a = _cluster_positions(frame_a, cluster_unit, labels)
    positions_b = _cluster_positions(frame_b, cluster_unit, labels)

    full_a = spec.fn(frame_a)
    full_b = spec.fn(frame_b)
    replicate_values: dict[str, list[float | None]] = {name: [] for name in full_a}
    for resample in resamples:
        pooled_a = spec.fn(_replicate(frame_a, positions_a, resample))
        pooled_b = spec.fn(_replicate(frame_b, positions_b, resample))
        for name in full_a:
            value_a = pooled_a[name].value
            value_b = pooled_b[name].value
            difference = None if value_a is None or value_b is None else value_a - value_b
            replicate_values[name].append(difference)

    intervals: dict[str, Interval] = {}
    for name in full_a:
        value_a, value_b = full_a[name].value, full_b[name].value
        estimate: float | None = None
        reason: str | None = None
        if value_a is None:
            reason = f"arm a: {full_a[name].reason}"
        elif value_b is None:
            reason = f"arm b: {full_b[name].reason}"
        else:
            estimate = value_a - value_b
        intervals[name] = _interval(estimate, reason, replicate_values[name],
                                    confidence, max_undefined_share)
    return intervals


def present_labels(
    resamples: list[list[str]], frame: pd.DataFrame, cluster_unit: str
) -> list[list[str]]:
    """Removes, from each resample, the labels of clusters with no rows in the frame.

    An exact-context comparison restricts both arms to some IDs, which can
    remove every row of a cluster. Such a cluster adds no rows to a
    replicate, so dropping its label leaves every replicate frame unchanged.
    It only lets paired_bootstrap accept the shared resamples.
    """
    present = set(frame[cluster_unit].astype(str))
    return [[label for label in resample if label in present] for resample in resamples]
