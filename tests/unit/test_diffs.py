"""Tests for line diffs and block extraction."""

from nep_eval.diffs import Block, extract_blocks, line_work, split_lines, unified_diff_text


def test_split_lines_only_on_newline() -> None:
    """Form feed and carriage return do not split lines."""
    assert split_lines("a\x0cb c\r\nd") == ["a\x0cb c\r\n", "d"]
    assert split_lines("x\n") == ["x\n"]
    assert split_lines("") == []


def test_insert_block() -> None:
    """A pure insertion is an empty range with the inserted text."""
    assert extract_blocks("a\nb\n", "a\nX\nb\n") == [Block("insert", 1, 1, "X\n")]
    assert line_work("a\nb\n", "a\nX\nb\n") == 1


def test_delete_block() -> None:
    """A pure deletion keeps the removed text as payload."""
    assert extract_blocks("a\nb\nc\n", "a\nc\n") == [Block("delete", 1, 2, "b\n")]
    assert line_work("a\nb\nc\n", "a\nc\n") == 1


def test_replace_block() -> None:
    """A replacement carries the new lines and counts both sides."""
    assert extract_blocks("a\nb\nc\n", "a\nB\nc\n") == [Block("replace", 1, 2, "B\n")]
    assert line_work("a\nb\nc\n", "a\nB\nc\n") == 2


def test_final_newline_change_is_replace() -> None:
    """Adding a final newline changes the last line, so it is a replace."""
    assert extract_blocks("a\nb", "a\nb\n") == [Block("replace", 1, 2, "b\n")]
    assert line_work("a\nb", "a\nb\n") == 2


def test_no_change_no_blocks() -> None:
    """Identical texts give no blocks and no work."""
    s = "a\nb\n"
    assert extract_blocks(s, s) == []
    assert line_work(s, s) == 0


def test_empty_to_text() -> None:
    """Text added to an empty file is an insert at line 0."""
    assert extract_blocks("", "a\n") == [Block("insert", 0, 0, "a\n")]


def test_unified_diff_marks_missing_final_newline() -> None:
    """Changing a last line without "\n" keeps "-b" and "+c" on separate lines, each with the marker."""
    assert unified_diff_text("a\nb", "a\nc") == (
        "--- \n+++ \n@@ -1,2 +1,2 @@\n a\n"
        "-b\n\\ No newline at end of file\n"
        "+c\n\\ No newline at end of file\n"
    )


def test_unified_diff_final_newline_only_change() -> None:
    """Adding only the final newline is a visible change of the one line."""
    assert unified_diff_text("x", "x\n") == (
        "--- \n+++ \n@@ -1 +1 @@\n-x\n\\ No newline at end of file\n+x\n"
    )
