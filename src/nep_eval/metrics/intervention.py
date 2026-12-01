"""Metric 4: false-intervention rate."""

import pandas as pd

from nep_eval.metrics.common import PooledValue, ratio, require_non_null, valid_rows


def pooled_fir(examples: pd.DataFrame) -> dict[str, PooledValue]:
    """Pools metric 4, FIR = sum_{E0} 1[|P_i| > 0] / |E0|.

    E0 is the valid rows with no reference blocks (|R_i| = 0). Also returns
    the no-edit prevalence |E0| / (number of valid rows), which the
    definition asks to be reported next to FIR.
    """
    metric = "metric 4 (FIR)"
    valid = valid_rows(examples, metric)
    require_non_null(valid, ["n_ref_blocks", "n_pred_blocks"], metric)
    e0 = valid[valid["n_ref_blocks"] == 0]
    n_false = float((e0["n_pred_blocks"] > 0).sum())
    return {
        "fir": ratio(
            n_false,
            float(len(e0)),
            len(e0),
            "no valid examples with a no-edit target (E0 empty)",
        ),
        "no_edit_prevalence": ratio(
            float(len(e0)), float(len(valid)), len(valid), "no valid examples"
        ),
    }
