"""Metric 1: full-state exact match at a fixed horizon."""

import pandas as pd

from nep_eval.metrics.common import PooledValue, ratio, require_non_null, valid_rows


def exact_match(predicted: str | None, reference: str) -> int:
    """Returns 1 if the prediction equals the reference exactly, else 0.

    Metric 1 in docs/project-context.md: the summand
    V_i * 1[y_hat_i == y_{i,h}]. Whitespace counts. A missing prediction
    scores 0, as the definition requires for invalid or missing outputs.
    """
    if predicted is None:
        return 0
    return int(predicted == reference)


def pooled_em(examples: pd.DataFrame, h: int) -> dict[str, PooledValue]:
    """Pools metric 1, EM_h = (1/|U_h|) * sum_{i in U_h} V_i * 1[y_hat = y_h].

    U_h is the rows whose status column is "ok" (censored rows are excluded).
    The column em_h{h} is already 0 for invalid predictions, so the plain sum
    is the numerator. The "_valid_only" variant keeps only valid rows and is a
    separately labeled complement, as the definition allows.
    """
    metric = f"metric 1 (em_h{h})"
    require_non_null(examples, [f"em_h{h}_status"], metric)
    ok = examples[examples[f"em_h{h}_status"] == "ok"]
    require_non_null(ok, [f"em_h{h}"], metric)
    valid_ok = valid_rows(ok, metric)
    return {
        f"em_h{h}": ratio(
            float(ok[f"em_h{h}"].sum()),
            float(len(ok)),
            len(ok),
            f"no examples with an observed reference at offset {h}",
        ),
        f"em_h{h}_valid_only": ratio(
            float(valid_ok[f"em_h{h}"].sum()),
            float(len(valid_ok)),
            len(valid_ok),
            f"no valid examples with an observed reference at offset {h}",
        ),
    }
