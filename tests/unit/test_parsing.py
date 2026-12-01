"""Tests for framing and the fenced_v1 parser."""

import pytest

from nep_eval.parsing import fence_for, frame, parse_fenced_v1

F = "```"


def test_fence_length() -> None:
    """The fence is one longer than the longest backtick run, minimum three."""
    assert fence_for(["a"]) == "```"
    assert fence_for(["x ```` y"]) == "`````"
    assert fence_for([]) == "```"


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("\n" + F, ""),
        ("x\n" + F, "x"),
        ("x\n\n" + F, "x\n"),
        ("x\n\n\n" + F, "x\n\n"),
    ],
)
def test_spec_examples(raw: str, expected: str) -> None:
    """Only the single framing newline is removed from the state."""
    result = parse_fenced_v1(raw, F)
    assert result.status == "valid"
    assert result.state == expected


@pytest.mark.parametrize("text", ["", "x", "x\n", "x\n\n", "a\r\nb\r\n", "s = '```'\n"])
def test_round_trip(text: str) -> None:
    """Text written after the opening line parses back to the same text."""
    f = fence_for([text])
    framed = frame(text, f)
    raw = framed[len(f) + 1 :]
    assert parse_fenced_v1(raw, f).state == text


def test_missing_framing_newline() -> None:
    """Output that is only the fence has no framing newline."""
    result = parse_fenced_v1("```", "```")
    assert result.status == "invalid"
    assert result.reason == "missing_framing_newline"


@pytest.mark.parametrize("raw", ["x = 1\n", ""])
def test_unterminated(raw: str) -> None:
    """Output with no closing fence line is invalid."""
    result = parse_fenced_v1(raw, F)
    assert result.status == "invalid"
    assert result.reason == "unterminated"


def test_longer_backtick_run_does_not_close() -> None:
    """A longer run of backticks is content, not a closing fence."""
    assert parse_fenced_v1("a\n````\nb\n```", F).state == "a\n````\nb"


def test_parse_trailing_text_and_spaced_fence() -> None:
    """A fence followed by a space is content; text after the real close is ignored."""
    assert parse_fenced_v1("a\n``` \nb\n```\nextra", F).state == "a\n``` \nb"
