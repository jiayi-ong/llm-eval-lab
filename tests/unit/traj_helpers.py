"""Shared builders for the trajectory-analysis tests: DECODE rows and Parquet files."""
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from nep_traj_analysis.decode import add_parsed_columns, order_rows

START = 1_700_000_000  # 2023-11-14T22:13:20Z; tests check this never reaches a prompt


def decode_row(**overrides: object) -> dict:
    """Returns one complete, valid DECODE row with fake values; keyword arguments replace fields."""
    row = {
        "outcome_completion_id": "g1",
        "edit_completion_id": "e1",
        "edit_timestamp": START,
        "outcome_timestamp": START + 6000,
        "is_outcome": False,
        "user_id": "user-secret",
        "model": "model-x",
        "edit_full_file": "def f():\n    return 1\n",
        "edit_full_snippet": "return 1",
        "edit_snippet": "return 1",
        "outcome": "return 2",
        "outcome_snippet": "return 2",
        "outcome_full_snippet": "return 2",
        "outcome_full_file": "def f():\n    return 2\n",
    }
    row.update(overrides)
    return row


def traj_rows(group_id: str, files: list[str], start: int = START) -> list[dict]:
    """Returns one row per file text for one group, 60 seconds apart.

    The edit snippet is the file's first line, so it is always contained in the file.
    """
    rows = []
    for index, text in enumerate(files):
        first_line = text.split("\n")[0]
        rows.append(decode_row(
            outcome_completion_id=group_id,
            edit_completion_id=f"{group_id}-e{index}",
            edit_timestamp=start + 60 * index,
            outcome_timestamp=start + 60 * len(files),
            edit_full_file=text,
            edit_full_snippet=first_line,
            edit_snippet=first_line,
        ))
    return rows


def write_parquet(directory: Path, name: str, rows: list[dict]) -> Path:
    """Writes rows to a Parquet file through pyarrow and returns its path."""
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / name
    pq.write_table(pa.Table.from_pylist(rows), path)
    return path


def ordered_frame(rows: list[dict]) -> pd.DataFrame:
    """Runs rows through the prepare steps up to ordering: locators, parsed columns, order."""
    df = pd.DataFrame(rows)
    df["source_file"] = "a.parquet"
    df["source_row"] = range(len(df))
    df, _ = add_parsed_columns(df)
    return order_rows(df, pd.Series(True, index=df.index))
