"""Cut a generated token row at its true end. Pure python, so CI can test it without torch."""

from collections.abc import Callable


def trim_generated(
    ids: list[int],
    eos_ids: set[int],
    stop_string: str,
    context_tail: str,
    max_new_tokens: int,
    decode: Callable[[list[int]], str],
) -> tuple[list[int], str]:
    """Return the kept ids and the stop reason for one generated row.

    Rows in a batch that finish early are padded, and the pad token may equal
    the EOS token. So the row ends at whichever comes first: the shortest prefix
    whose text contains the stop string, or the first EOS token (kept).
    Anything after that point is padding and is dropped.

    Hugging Face checks the stop string on the whole sequence, prompt included.
    The prompt ends with "\n", so a first generated token "```" already stops
    generation on the stop string "\n```". The search therefore runs over
    context_tail + decoded prefix, where context_tail is the last
    len(stop_string) - 1 characters of the prompt. That is the longest prompt
    part a match can use while still needing at least one generated character.

    Raises:
        ValueError: If the row ends early with neither a stop string nor an EOS.
    """
    assert len(context_tail) < len(stop_string), "context_tail alone must not contain the stop string"
    eos_positions = [i for i, token in enumerate(ids) if token in eos_ids]
    searchable = ids[: eos_positions[0] + 1] if eos_positions else ids

    stop_length: int | None = None
    if stop_string in context_tail + decode(searchable):
        # Binary search for the shortest prefix length whose text has the stop string.
        low, high = 1, len(searchable)
        while low < high:
            mid = (low + high) // 2
            if stop_string in context_tail + decode(searchable[:mid]):
                high = mid
            else:
                low = mid + 1
        stop_length = low

    if stop_length is not None and (not eos_positions or stop_length <= eos_positions[0]):
        return ids[:stop_length], "stop_string"
    if eos_positions:
        return ids[: eos_positions[0] + 1], "eos"
    if len(ids) == max_new_tokens:
        return ids, "max_new_tokens"
    raise ValueError("Row ended before max_new_tokens with no stop string and no EOS")
