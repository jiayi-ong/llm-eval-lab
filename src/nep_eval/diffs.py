"""Line diffs between two file states, and the edit blocks derived from them."""

import difflib
from dataclasses import dataclass
from difflib import SequenceMatcher

DIFF_VERSION = "diff_v1"


@dataclass(frozen=True)
class Block:
    """One contiguous edit, positioned in the current file.

    Attributes:
        op: One of "insert", "delete" or "replace".
        start: First affected line of the current file (0-based).
        end: One past the last affected line. Equal to start for an insert.
        payload: Inserted lines for insert and replace; removed lines for delete.
    """

    op: str
    start: int
    end: int
    payload: str


def split_lines(text: str) -> list[str]:
    """Splits text on "\n" only, keeping the line ends.

    Unlike str.splitlines, this does not split on form feeds, "\r" alone or
    other Unicode separators, so line numbers match what an editor shows.
    The empty string gives an empty list.
    """
    parts = text.split("\n")
    lines = [part + "\n" for part in parts[:-1]]
    if parts[-1] != "":
        lines.append(parts[-1])
    return lines


def unified_diff_text(a: str, b: str, n: int = 3) -> str:
    """Returns the unified line diff from a to b, with n lines of context.

    Lines come from split_lines. A diff line without a final newline (the last
    line of a file that has none) is followed by git's standard
    "\\ No newline at end of file" marker line. Without it, that line would be
    glued to the next diff line, and a change of only the final newline would
    be invisible.
    """
    out: list[str] = []
    for line in difflib.unified_diff(split_lines(a), split_lines(b), n=n):
        if line.endswith("\n"):
            out.append(line)
        else:
            out.append(line + "\n\\ No newline at end of file\n")
    return "".join(out)


def _opcodes(a: str, b: str) -> list[tuple[str, int, int, int, int]]:
    """Returns the non-equal difflib opcodes between the lines of a and b."""
    matcher = SequenceMatcher(None, split_lines(a), split_lines(b), autojunk=False)
    return [op for op in matcher.get_opcodes() if op[0] != "equal"]


def extract_blocks(current: str, other: str) -> list[Block]:
    """Returns one Block per non-equal difflib opcode from current to other."""
    a_lines = split_lines(current)
    b_lines = split_lines(other)
    blocks: list[Block] = []
    for tag, i1, i2, j1, j2 in _opcodes(current, other):
        if tag == "insert":
            blocks.append(Block("insert", i1, i1, "".join(b_lines[j1:j2])))
        elif tag == "delete":
            blocks.append(Block("delete", i1, i2, "".join(a_lines[i1:i2])))
        else:
            blocks.append(Block("replace", i1, i2, "".join(b_lines[j1:j2])))
    return blocks


def line_work(a: str, b: str) -> int:
    """Returns the sum of removed plus added lines over all non-equal opcodes.

    This is the amount of line work implied by difflib's opcodes. It is not
    claimed to be a minimal edit distance, because SequenceMatcher does not
    guarantee a shortest edit script.
    """
    return sum((i2 - i1) + (j2 - j1) for _, i1, i2, j1, j2 in _opcodes(a, b))
