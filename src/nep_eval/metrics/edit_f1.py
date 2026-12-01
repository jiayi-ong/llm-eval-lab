"""Metric 3: joint edit precision, recall and micro-F1."""

import pandas as pd

from nep_eval.metrics.common import PooledValue, ratio, require_non_null, valid_rows


def pooled_edit(examples: pd.DataFrame) -> dict[str, PooledValue]:
    """Pools metric 3 over valid rows as ratios of sums, not means of ratios.

    Precision = sum M / sum |P|, Recall = sum M / sum |R|,
    F1 = 2 * sum M / (sum |P| + sum |R|). Here M is match_credit,
    |P| is n_pred_blocks and |R| is n_ref_blocks. A zero denominator is
    unavailable, so no-edit rows alone never give a perfect F1.
    """
    metric = "metric 3 (edit F1)"
    valid = valid_rows(examples, metric)
    require_non_null(valid, ["match_credit", "n_pred_blocks", "n_ref_blocks"], metric)
    n = len(valid)
    m = float(valid["match_credit"].sum())
    p = float(valid["n_pred_blocks"].sum())
    r = float(valid["n_ref_blocks"].sum())
    return {
        "edit_precision": ratio(m, p, n, "no predicted edit blocks (sum |P| = 0)"),
        "edit_recall": ratio(m, r, n, "no reference edit blocks (sum |R| = 0)"),
        "edit_f1": ratio(
            2 * m, p + r, n, "no predicted and no reference edit blocks (sum |P| + sum |R| = 0)"
        ),
    }
