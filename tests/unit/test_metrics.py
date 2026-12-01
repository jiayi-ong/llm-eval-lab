"""Tests for metrics 1-5, per example and pooled."""

import pandas as pd
import pytest

from nep_eval.metrics.common import PooledValue, ratio
from nep_eval.metrics.edit_f1 import pooled_edit
from nep_eval.metrics.exact_match import exact_match, pooled_em
from nep_eval.metrics.intervention import pooled_fir
from nep_eval.metrics.jaccard import line_jaccard, pooled_jaccard
from nep_eval.metrics.work import pooled_work


def test_ratio_zero_denominator_is_unavailable() -> None:
    """A zero denominator gives no value and the given reason."""
    result = ratio(0.0, 0.0, 0, "empty")
    assert result == PooledValue(None, 0.0, 0.0, 0, "empty")


def test_exact_match_per_example() -> None:
    """Equality is exact and a missing prediction scores 0."""
    assert exact_match("a\n", "a\n") == 1
    assert exact_match("a \n", "a\n") == 0
    assert exact_match(None, "a\n") == 0


def test_em_counts_invalid_as_zero() -> None:
    """Invalid rows stay in the denominator of EM but not of valid-only EM."""
    df = pd.DataFrame(
        {
            "is_valid": [True, True, True, False],
            "em_h1": [1, 1, 0, 0],
            "em_h1_status": ["ok", "ok", "ok", "ok"],
        }
    )
    out = pooled_em(df, 1)
    assert out["em_h1"].value == 0.5
    assert out["em_h1"].n_eligible == 4
    assert out["em_h1_valid_only"].value == 2 / 3
    assert out["em_h1_valid_only"].n_eligible == 3


def test_em_censored_excluded() -> None:
    """A censored row is not eligible."""
    df = pd.DataFrame(
        {
            "is_valid": [True, True],
            "em_h2": [1, None],
            "em_h2_status": ["ok", "censored"],
        }
    )
    out = pooled_em(df, 2)
    assert out["em_h2"].n_eligible == 1
    assert out["em_h2"].value == 1.0


def test_jaccard_both_empty_is_one() -> None:
    """Two files with no non-blank lines score 1."""
    assert line_jaccard("", "  \n\n") == 1.0


def test_jaccard_hand() -> None:
    """Sets {a, b} and {b, c} share 1 of 3 lines."""
    assert line_jaccard("a\n b \n", "b\nc\n") == 1 / 3


def test_jaccard_macro_over_valid_rows() -> None:
    """The macro mean skips invalid rows, whose jaccard is null."""
    df = pd.DataFrame({"is_valid": [True, True, False], "jaccard": [1.0, 0.0, None]})
    out = pooled_jaccard(df)["jaccard_macro"]
    assert out.value == 0.5
    assert out.n_eligible == 2


def _edit_frame(rows: list[tuple[float, int, int]]) -> pd.DataFrame:
    """Builds an all-valid frame from (M, P, R) tuples."""
    return pd.DataFrame(
        {
            "is_valid": [True] * len(rows),
            "match_credit": [r[0] for r in rows],
            "n_pred_blocks": [r[1] for r in rows],
            "n_ref_blocks": [r[2] for r in rows],
        }
    )


def test_edit_pooled_not_macro() -> None:
    """F1 is 2*sum(M)/(sum(P)+sum(R)), not the mean of per-row F1."""
    out = pooled_edit(_edit_frame([(1, 1, 1), (0, 3, 1)]))
    assert out["edit_f1"].value == 2 * 1 / (4 + 2)
    assert out["edit_precision"].value == 1 / 4
    assert out["edit_recall"].value == 1 / 2


def test_edit_f1_unavailable_when_empty() -> None:
    """With no predicted and no reference blocks, all three are unavailable."""
    out = pooled_edit(_edit_frame([(0, 0, 0), (0, 0, 0)]))
    for key in ("edit_precision", "edit_recall", "edit_f1"):
        assert out[key].value is None
        assert out[key].reason


def test_no_edit_rows_do_not_give_perfect_f1() -> None:
    """A single no-edit row with an empty prediction does not give F1 = 1."""
    out = pooled_edit(_edit_frame([(0, 0, 0)]))
    assert out["edit_f1"].value is None


def test_edit_ignores_invalid_rows() -> None:
    """Invalid rows (null credit and counts) are not pooled."""
    df = pd.DataFrame(
        {
            "is_valid": [True, False],
            "match_credit": [1.0, None],
            "n_pred_blocks": [1, None],
            "n_ref_blocks": [1, 5],
        }
    )
    out = pooled_edit(df)
    assert out["edit_f1"].value == 1.0
    assert out["edit_f1"].n_eligible == 1


def test_fir_hand() -> None:
    """E0 has 3 rows and one of them predicts an edit."""
    df = pd.DataFrame(
        {
            "is_valid": [True, True, True, True, False],
            "n_ref_blocks": [0, 0, 0, 2, 0],
            "n_pred_blocks": [1, 0, 0, 1, None],
        }
    )
    out = pooled_fir(df)
    assert out["fir"].value == 1 / 3
    assert out["fir"].n_eligible == 3
    assert out["no_edit_prevalence"].value == 3 / 4
    assert out["no_edit_prevalence"].n_eligible == 4


def test_fir_unavailable_empty_e0() -> None:
    """Without no-edit targets FIR is unavailable but prevalence is 0."""
    df = pd.DataFrame(
        {"is_valid": [True], "n_ref_blocks": [1], "n_pred_blocks": [1]}
    )
    out = pooled_fir(df)
    assert out["fir"].value is None
    assert out["fir"].reason
    assert out["no_edit_prevalence"].value == 0.0


def _work_frame(rows: list[tuple[int, float | None]]) -> pd.DataFrame:
    """Builds an all-valid frame from (W, D) tuples."""
    return pd.DataFrame(
        {
            "is_valid": [True] * len(rows),
            "work_needed": [r[0] for r in rows],
            "work_remaining": [r[1] for r in rows],
        }
    )


def test_work_reduction_hand() -> None:
    """Ratio of totals, and negative when the prediction adds work."""
    out = pooled_work(_work_frame([(2, 0), (4, 6)]))["work_reduction"]
    assert out.value == 1 - 6 / 6
    assert out.numerator == 0
    assert out.denominator == 6
    assert pooled_work(_work_frame([(2, 3)]))["work_reduction"].value == -0.5


def test_work_excludes_no_edit_targets() -> None:
    """Rows with W = 0 are not eligible; all-zero W is unavailable."""
    out = pooled_work(_work_frame([(0, 5), (2, 1)]))["work_reduction"]
    assert out.n_eligible == 1
    assert out.value == 0.5
    empty = pooled_work(_work_frame([(0, 0)]))["work_reduction"]
    assert empty.value is None
    assert empty.reason


def test_null_in_valid_row_raises() -> None:
    """A null where a valid row must be filled fails instead of skewing the sum."""
    jac = pd.DataFrame({"is_valid": [True, True], "jaccard": [1.0, None]})
    with pytest.raises(AssertionError, match="jaccard"):
        pooled_jaccard(jac)
    edit = _edit_frame([(1, 1, 1), (0, 1, 1)])
    edit.loc[1, "match_credit"] = None
    with pytest.raises(AssertionError, match="match_credit"):
        pooled_edit(edit)
    work = _work_frame([(2, 1), (2, None)])
    with pytest.raises(AssertionError, match="work_remaining"):
        pooled_work(work)
    fir = pd.DataFrame({"is_valid": [True], "n_ref_blocks": [0], "n_pred_blocks": [None]})
    with pytest.raises(AssertionError, match="n_pred_blocks"):
        pooled_fir(fir)
    em = pd.DataFrame({"is_valid": [True], "em_h1": [None], "em_h1_status": ["ok"]})
    with pytest.raises(AssertionError, match="em_h1"):
        pooled_em(em, 1)
    null_valid = pd.DataFrame({"is_valid": [True, None], "jaccard": [1.0, 1.0]})
    with pytest.raises(AssertionError, match="is_valid"):
        pooled_jaccard(null_valid)
