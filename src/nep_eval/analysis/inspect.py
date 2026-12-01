"""Case inspection (spec 9): a readable view of one example's states and diffs."""

import pandas as pd

from nep_eval.diffs import unified_diff_text

STATUS_COLUMNS = ("generation_status", "failure_reason", "parse_status", "parse_reason", "is_valid")


def show_case(examples: pd.DataFrame, example_id: str, condition_id: str) -> str:
    """Formats one example of one condition for reading.

    Args:
        examples: An examples table (one or more conditions).
        example_id: The example to show.
        condition_id: The condition whose row to show.

    Returns:
        The status lines, then the unified diff current→target, then either
        the diff current→predicted (for a valid prediction) or the parse and
        generation reasons (when there is no valid prediction).
    """
    match = ((examples["example_id"] == example_id).to_numpy(dtype=bool)
             & (examples["condition_id"] == condition_id).to_numpy(dtype=bool))
    rows = examples[match]
    assert len(rows) == 1, f"expected one row for ({example_id}, {condition_id}), found {len(rows)}"
    row = rows.iloc[0]

    parts = [f"example_id: {example_id}\n", f"condition_id: {condition_id}\n"]
    parts.extend(f"{column}: {row[column]}\n" for column in STATUS_COLUMNS)
    parts.append("\n== current→target ==\n")
    parts.append(unified_diff_text(row["current_state"], row["target_state"]))
    if bool(row["is_valid"]):
        parts.append("\n== current→predicted ==\n")
        parts.append(unified_diff_text(row["current_state"], row["predicted_state"]))
    else:
        parts.append("\n== no valid prediction ==\n")
        parts.append(f"parse_status: {row['parse_status']}, parse_reason: {row['parse_reason']}\n")
        parts.append(f"generation_status: {row['generation_status']}, "
                     f"failure_reason: {row['failure_reason']}\n")
    return "".join(parts)
