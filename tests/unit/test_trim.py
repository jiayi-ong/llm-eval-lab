"""Tests for trimming generated rows. They need no torch."""

from nep_eval.generators.trim import trim_generated


def _decode(ids: list[int]) -> str:
    return "".join(chr(i) for i in ids)


A, B, N, EOS, PAD = 65, 66, 10, 0, 1  # N is "\n"


def test_stop_string_then_pad_equal_to_eos() -> None:
    """Padding that equals EOS after a stop string is dropped, not read as EOS."""
    ids = [A, N, N, EOS, EOS]
    kept, reason = trim_generated(ids, {EOS}, "\n\n", "", 5, _decode)
    assert (kept, reason) == ([A, N, N], "stop_string")


def test_eos_before_stop_string() -> None:
    """An EOS before any stop string ends the row and is kept."""
    kept, reason = trim_generated([A, EOS, N, N], {EOS}, "\n\n", "", 4, _decode)
    assert (kept, reason) == ([A, EOS], "eos")


def test_pad_different_from_eos_after_stop_string() -> None:
    """Padding with a separate pad id after a stop string is dropped."""
    kept, reason = trim_generated([A, N, N, PAD, PAD], {EOS}, "\n\n", "", 5, _decode)
    assert (kept, reason) == ([A, N, N], "stop_string")


def test_max_length_without_stop() -> None:
    """A full-length row with no stop string and no EOS hit the cap."""
    kept, reason = trim_generated([A, B, A], {EOS}, "\n\n", "", 3, _decode)
    assert (kept, reason) == ([A, B, A], "max_new_tokens")


T = 96  # "`"


def test_stop_string_matched_across_prompt_boundary() -> None:
    """A first token "```" after a prompt ending in "\n" is a stop, with that one token kept."""
    fence_token = 1000  # decodes to "```", like a single BPE token
    ids = [fence_token, PAD, PAD]

    def decode(token_ids: list[int]) -> str:
        """Decodes fence_token to three backticks and other ids as characters."""
        return "".join("```" if i == fence_token else chr(i) for i in token_ids)

    kept, reason = trim_generated(ids, {EOS}, "\n```", "\n", 3, decode)
    assert (kept, reason) == ([fence_token], "stop_string")


def test_context_tail_does_not_create_false_match() -> None:
    """A prompt ending "\n```\n" already holds the stop string, but its tail "``\n" plus "ab" does not.

    So the row is not cut: it is full length and hit the cap.
    """
    kept, reason = trim_generated([A, B], {EOS}, "\n```", "``\n", 2, _decode)
    assert (kept, reason) == ([A, B], "max_new_tokens")


def test_context_tail_completes_stop_with_one_character() -> None:
    """With tail "\n``", one generated "`" completes the stop string and later ids are dropped."""
    kept, reason = trim_generated([T, A, PAD], {EOS}, "\n```", "\n``", 3, _decode)
    assert (kept, reason) == ([T], "stop_string")
