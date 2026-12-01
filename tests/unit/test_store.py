"""Tests for the append-only observation store."""
from pathlib import Path

import pytest

from nep_eval.store import IntegrityError, append_records, read_jsonl, read_observations


def test_append_and_read(tmp_path: Path) -> None:
    """Records appended in two calls are read back in order."""
    path = tmp_path / "a.jsonl"
    append_records(path, [{"example_id": "a", "candidate_index": 0}])
    append_records(path, [{"example_id": "b", "candidate_index": 1}])
    records, truncated = read_jsonl(path)
    assert [r["example_id"] for r in records] == ["a", "b"]
    assert truncated is False


def test_truncated_last_line_ignored(tmp_path: Path) -> None:
    """A partial last line without newline is dropped and flagged."""
    path = tmp_path / "a.jsonl"
    append_records(path, [{"example_id": "a"}, {"example_id": "b"}])
    with path.open("a", encoding="utf-8") as f:
        f.write('{"example_id": "t')
    records, truncated = read_jsonl(path)
    assert len(records) == 2
    assert truncated is True


def test_valid_json_without_newline_is_truncated(tmp_path: Path) -> None:
    """A final line that parses but has no newline is still treated as truncated."""
    path = tmp_path / "a.jsonl"
    path.write_bytes(b'{"example_id": "a"}\n{"example_id": "b"}')
    records, truncated = read_jsonl(path)
    assert [r["example_id"] for r in records] == ["a"]
    assert truncated is True


def test_corrupt_interior_line_raises(tmp_path: Path) -> None:
    """A bad line that is not the last one raises, naming file and line number."""
    path = tmp_path / "a.jsonl"
    path.write_bytes(b'{"example_id": "a"}\nnot json\n{"example_id": "c"}\n')
    with pytest.raises(IntegrityError, match=r"a\.jsonl.*line 2"):
        read_jsonl(path)


def test_blank_line_raises(tmp_path: Path) -> None:
    """The writer never produces blank lines, so one is an integrity error."""
    path = tmp_path / "a.jsonl"
    path.write_bytes(b'{"example_id": "a"}\n\n{"example_id": "c"}\n')
    with pytest.raises(IntegrityError, match="line 2"):
        read_jsonl(path)


def test_store_non_ascii(tmp_path: Path) -> None:
    """Non-ASCII text round-trips unchanged."""
    path = tmp_path / "a.jsonl"
    append_records(path, [{"text": "ä→"}])
    records, _ = read_jsonl(path)
    assert records[0]["text"] == "ä→"


def test_read_observations_sorted_and_reports_truncated(tmp_path: Path) -> None:
    """Files are read in sorted name order and truncated ones are named."""
    append_records(tmp_path / "b.jsonl", [{"example_id": "b"}])
    append_records(tmp_path / "a.jsonl", [{"example_id": "a"}])
    with (tmp_path / "b.jsonl").open("a", encoding="utf-8") as f:
        f.write('{"x')
    records, truncated_files = read_observations(tmp_path)
    assert [r["example_id"] for r in records] == ["a", "b"]
    assert truncated_files == ["b.jsonl"]


def test_tail_cut_inside_multibyte_character(tmp_path: Path) -> None:
    """A tail cut in the middle of a UTF-8 character is truncated, not a crash."""
    path = tmp_path / "a.jsonl"
    path.write_bytes(b'{"example_id": "a"}\n{"t": "\xc3')
    records, truncated = read_jsonl(path)
    assert len(records) == 1
    assert truncated is True


def test_invalid_utf8_interior_line_raises(tmp_path: Path) -> None:
    """Invalid UTF-8 on a non-final line is an integrity error naming the line."""
    path = tmp_path / "a.jsonl"
    path.write_bytes(b'{"t": "\xc3"}\n{"example_id": "b"}\n')
    with pytest.raises(IntegrityError, match="line 1"):
        read_jsonl(path)


def test_newline_terminated_bad_last_line_is_truncated(tmp_path: Path) -> None:
    """A last line that ends in a newline but does not parse counts as truncated."""
    path = tmp_path / "a.jsonl"
    path.write_bytes(b'{"example_id": "a"}\n{"example_id": \n')
    records, truncated = read_jsonl(path)
    assert [r["example_id"] for r in records] == ["a"]
    assert truncated is True
