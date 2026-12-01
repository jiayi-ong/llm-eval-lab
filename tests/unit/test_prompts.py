"""Tests for the prompt registry and the basic_diffs_v1 template."""

import pytest

from nep_eval.data import FileState, Step
from nep_eval.prompts import ContextOverflow, get_prompt, render_basic_diffs_v1


def make_steps(*texts: str) -> list[Step]:
    """Builds single-file steps from texts."""
    return [Step(i, [FileState("a.py", t, None)], {}) for i, t in enumerate(texts)]


def test_no_history_renders_none() -> None:
    """One visible step has no diffs, so the history says (none)."""
    out = render_basic_diffs_v1(make_steps("x = 1\n"), "python", 10_000, len)
    assert "### Recent changes (oldest first)\n(none)\n" in out.text
    assert out.context_length_used == 1
    assert out.dropped_diffs == 0
    assert out.text.endswith("```python\n")


def test_diffs_oldest_first() -> None:
    """The first diff appears before the second."""
    steps = make_steps("a = 1\n", "a = 2\n", "a = 3\n")
    out = render_basic_diffs_v1(steps, "python", 10_000, len)
    assert out.text.index("-a = 1") < out.text.index("-a = 2")
    assert out.context_length_used == 3


def test_truncation_drops_oldest() -> None:
    """A budget one character short of the full prompt drops only the oldest diff."""
    steps = make_steps("a = 1\n", "a = 2\n", "a = 3\n")
    full = render_basic_diffs_v1(steps, "python", 10_000, len)
    out = render_basic_diffs_v1(steps, "python", len(full.text) - 1, len)
    assert out.dropped_diffs == 1
    assert out.context_length_used == 2
    assert "-a = 2" in out.text
    assert "-a = 1" not in out.text


def test_overflow_raises() -> None:
    """A budget smaller than the current file alone cannot be met."""
    with pytest.raises(ContextOverflow):
        render_basic_diffs_v1(make_steps("x = 1\n"), "python", 5, len)


def test_fence_lengthened_for_backticks() -> None:
    """A current file with a run of four backticks forces a five-backtick fence."""
    out = render_basic_diffs_v1(make_steps("````\n"), "python", 10_000, len)
    assert out.fence == "`````"


def test_fence_ignores_dropped_diffs() -> None:
    """Backticks only in a dropped oldest diff do not lengthen the fence."""
    steps = make_steps("````\n", "b\n", "c\n", "d\n")
    full = render_basic_diffs_v1(steps, "python", 10_000, len)
    assert full.fence == "`````"
    out = render_basic_diffs_v1(steps, "python", len(full.text) - 1, len)
    assert out.dropped_diffs == 1
    assert out.fence == "```"


def test_unknown_prompt_raises() -> None:
    """An unknown name raises KeyError that lists the known names."""
    with pytest.raises(KeyError, match="basic_diffs_v1"):
        get_prompt("nope")


def test_prompt_diff_keeps_lines_apart_without_final_newline() -> None:
    """A file without a final newline gives separate "-b" and "+c" lines in the prompt diff."""
    out = render_basic_diffs_v1(make_steps("a\nb", "a\nc"), "python", 10_000, len)
    assert "-b\n\\ No newline at end of file\n+c\n\\ No newline at end of file\n" in out.text
    assert "-b+c" not in out.text
