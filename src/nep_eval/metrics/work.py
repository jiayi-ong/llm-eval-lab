"""Metric 5: pooled remaining-work reduction."""

import pandas as pd

from nep_eval.metrics.common import PooledValue, ratio, require_non_null, valid_rows


def pooled_work(examples: pd.DataFrame) -> dict[str, PooledValue]:
    """Pools metric 5, 1 - sum_{E+} D_i / sum_{E+} W_i.

    E+ is the valid rows with W_i > 0 (work_needed). D_i is work_remaining.
    The numerator stored is sum W - sum D, so value = numerator / denominator
    equals 1 - sum D / sum W. It is a ratio of totals, not a mean of
    per-example reductions.
    """
    metric = "metric 5 (work_reduction)"
    valid = valid_rows(examples, metric)
    require_non_null(valid, ["work_needed", "work_remaining"], metric)
    e_plus = valid[valid["work_needed"] > 0]
    w = float(e_plus["work_needed"].sum())
    d = float(e_plus["work_remaining"].sum())
    return {
        "work_reduction": ratio(
            w - d,
            w,
            len(e_plus),
            "no valid examples with a non-empty target change (E+ empty)",
        )
    }
