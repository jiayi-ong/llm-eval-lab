"""Framing of prompt text and the fenced_v1 parser for model output (spec 7.3, 8.1 step 4)."""

import re
from dataclasses import dataclass

PARSER_VERSION = "fenced_v1"


@dataclass(frozen=True)
class ParseResult:
    """Outcome of parsing one raw model output.

    Attributes:
        status: "valid" or "invalid".
        state: The parsed state text when valid, otherwise None.
        reason: Why parsing failed when invalid, otherwise None.
    """

    status: str
    state: str | None
    reason: str | None


def fence_for(texts: list[str]) -> str:
    """Returns a backtick fence longer than any backtick run in the texts (minimum 3)."""
    longest = 0
    for text in texts:
        for run in re.findall(r"`+", text):
            longest = max(longest, len(run))
    return "`" * max(3, longest + 1)


def frame(text: str, fence: str, info: str = "") -> str:
    """Wraps text between an opening and a closing fence line, each ending the text with one newline."""
    return fence + info + "\n" + text + "\n" + fence


def parse_fenced_v1(raw_output: str, fence: str) -> ParseResult:
    """Extracts the state from raw model output, removing exactly one framing newline.

    The prompt already wrote the opening fence line, so the model output is the
    state followed by "\n" and the closing fence. No other whitespace is changed.

    Args:
        raw_output: The model output exactly as returned.
        fence: The fence string used in the prompt.

    Returns:
        A ParseResult that is valid with the state, or invalid with a reason.
    """
    if raw_output.startswith(fence) and (
        len(raw_output) == len(fence) or raw_output[len(fence)] == "\n"
    ):
        return ParseResult("invalid", None, "missing_framing_newline")

    closing = "\n" + fence
    start = 0
    while True:
        i = raw_output.find(closing, start)
        if i == -1:
            return ParseResult("invalid", None, "unterminated")
        end = i + 1 + len(fence)
        # A closing fence must be the whole line: a longer backtick run is content.
        if end == len(raw_output) or raw_output[end] == "\n":
            return ParseResult("valid", raw_output[:i], None)
        start = i + 1
