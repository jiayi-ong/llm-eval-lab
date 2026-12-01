"""Shared result type for pooled metrics."""

from dataclasses import dataclass

import pandas as pd


@dataclass(frozen=True)
class PooledValue:
    """One pooled metric value with the counts needed to audit it.

    Attributes:
        value: numerator / denominator, or None when unavailable.
        numerator: The summed numerator.
        denominator: The summed denominator.
        n_eligible: Number of example rows that were pooled.
        reason: Why the value is unavailable, or None when it is available.
    """

    value: float | None
    numerator: float
    denominator: float
    n_eligible: int
    reason: str | None


def ratio(
    numerator: float, denominator: float, n_eligible: int, empty_reason: str
) -> PooledValue:
    """Builds a PooledValue; an empty denominator is unavailable, not zero.

    This follows the rule in "Shared notation and reporting rules" of
    docs/project-context.md: undefined denominators give an unavailable value
    and a reason.
    """
    if denominator == 0:
        return PooledValue(None, numerator, denominator, n_eligible, empty_reason)
    return PooledValue(numerator / denominator, numerator, denominator, n_eligible, None)


def require_non_null(frame: pd.DataFrame, columns: list[str], metric: str) -> None:
    """Fails fast if any of the given columns has a null in the given rows.

    pandas sums skip nulls and `null > 0` is False, so a null would give a
    plausible but wrong pooled number. Callers pass only the rows for which
    the column must be filled.
    """
    for column in columns:
        assert frame[column].notna().all(), (
            f"{metric}: column '{column}' has null values in rows where it must be filled"
        )


def valid_rows(examples: pd.DataFrame, metric: str) -> pd.DataFrame:
    """Returns the rows with is_valid true, after checking is_valid has no nulls.

    A plain astype(bool) would turn a null into True, so the check comes first.
    """
    require_non_null(examples, ["is_valid"], metric)
    return examples[examples["is_valid"].astype(bool)]
