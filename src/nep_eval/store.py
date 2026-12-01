"""Append-only JSONL observation store.

Each record is one JSON line. A crash in the middle of a write can leave a
partial last line; readers detect and ignore it instead of failing.
"""
import json
import os
from pathlib import Path


class IntegrityError(ValueError):
    """Raised when a stored file has damage that is not a truncated tail."""


def append_records(path: Path, records: list[dict]) -> None:
    """Append records as JSON lines, then flush and fsync to disk.

    Args:
        path: The JSONL file. It is created if missing.
        records: JSON-serializable dicts, one line each.
    """
    with path.open("a", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
        f.flush()
        os.fsync(f.fileno())


def read_jsonl(path: Path) -> tuple[list[dict], bool]:
    """Read a JSONL file written by `append_records`.

    The last line is treated as truncated (dropped, flag set) if it lacks the
    trailing newline or fails to parse. An interrupted write can leave valid
    looking JSON without a newline, so a missing newline alone is enough.
    Blank lines are never written by us, so a blank line anywhere is damage.

    Args:
        path: The JSONL file.

    Returns:
        The parsed records and whether a truncated tail was dropped.

    Raises:
        IntegrityError: If any line other than a truncated last line is bad.
    """
    # Split raw bytes on b"\n" only, so characters such as U+2028 inside strings
    # are safe. Each line is decoded separately so that a tail cut in the middle
    # of a multi-byte character cannot crash the whole read.
    lines = path.read_bytes().split(b"\n")
    # After the split, the last item is b"" if the file ends with a newline.
    # A non-empty last item has no newline, so it is truncated and never decoded.
    truncated = lines.pop() != b""

    records: list[dict] = []
    for index, line in enumerate(lines):
        line_number = index + 1
        is_last_line = index == len(lines) - 1
        if line == b"":
            raise IntegrityError(f"{path}: blank line at line {line_number}")
        try:
            records.append(json.loads(line.decode("utf-8")))
        except ValueError as error:  # JSONDecodeError and UnicodeDecodeError
            if is_last_line and not truncated:
                truncated = True
                continue
            raise IntegrityError(f"{path}: corrupt line {line_number}") from error
    return records, truncated


def read_observations(obs_dir: Path) -> tuple[list[dict], list[str]]:
    """Read every `*.jsonl` file in a directory, in sorted filename order.

    Args:
        obs_dir: Directory of observation files.

    Returns:
        All records, and the names of files whose tail was truncated.
    """
    all_records: list[dict] = []
    truncated_files: list[str] = []
    for path in sorted(obs_dir.glob("*.jsonl")):
        records, truncated = read_jsonl(path)
        all_records.extend(records)
        if truncated:
            truncated_files.append(path.name)
    return all_records, truncated_files
