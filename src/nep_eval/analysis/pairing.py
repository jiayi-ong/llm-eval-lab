"""Aligning two conditions on their shared schedule and common populations (spec 9)."""

import pandas as pd

from nep_eval.metrics.common import require_non_null


def assert_same_schedule(a: pd.DataFrame, b: pd.DataFrame) -> None:
    """Raises ValueError if the two conditions have different example_id sets (spec 9)."""
    ids_a = set(a["example_id"])
    ids_b = set(b["example_id"])
    if ids_a != ids_b:
        only_a = sorted(ids_a - ids_b)[:5]
        only_b = sorted(ids_b - ids_a)[:5]
        raise ValueError(
            f"conditions have different schedules; only in a (up to 5): {only_a}; "
            f"only in b (up to 5): {only_b}"
        )


def paired_frames(
    a: pd.DataFrame, b: pd.DataFrame, population: str
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Aligns two conditions on example_id and keeps the common population.

    Args:
        a: Examples table of arm a.
        b: Examples table of arm b.
        population: "scheduled" keeps all shared IDs; "valid" keeps the IDs
            that are valid in both arms.

    Returns:
        Both frames restricted to the same IDs, sorted by example_id, so row i
        of one is the same example as row i of the other.

    Raises:
        ValueError: On a schedule mismatch or an unknown population.
    """
    assert_same_schedule(a, b)
    # Sorting aligns the rows only if each ID occurs once per arm.
    assert a["example_id"].is_unique and b["example_id"].is_unique, "duplicate example_id"
    a = a.sort_values("example_id").reset_index(drop=True)
    b = b.sort_values("example_id").reset_index(drop=True)
    if population == "scheduled":
        return a, b
    if population == "valid":
        require_non_null(a, ["is_valid"], "paired_frames (a)")
        require_non_null(b, ["is_valid"], "paired_frames (b)")
        keep = a["is_valid"].to_numpy(dtype=bool) & b["is_valid"].to_numpy(dtype=bool)
        return a[keep].reset_index(drop=True), b[keep].reset_index(drop=True)
    raise ValueError(f"unknown population {population!r}")


def exact_context_ids(a: pd.DataFrame, b: pd.DataFrame) -> set[str]:
    """Returns the IDs whose used context equals the requested cap in both arms (spec 9).

    Rows are treated by generation status as follows:
    - completed and failed rows carry the context_length_used of their
      rendered prompt (a failed row takes it from its last failed record), so
      they are exact when it equals the cap. A failed row that enters the set
      then counts as not valid in the comparison, as it should.
    - skipped rows (context_overflow) have no prompt, so context_length_used
      is null and they are never exact: not even the current file fit.
    - missing rows have no record, so context_length_used is null and they
      are excluded. They are not lost silently: comparison_table reports every
      row removed here in n_excluded_exact_filter.
    """
    assert_same_schedule(a, b)

    def exact(frame: pd.DataFrame) -> set[str]:
        """IDs of one arm where context_length_used == requested_context_cap."""
        match = (frame["context_length_used"] == frame["requested_context_cap"]).fillna(False)
        return set(frame.loc[match.to_numpy(dtype=bool), "example_id"])

    return exact(a) & exact(b)
