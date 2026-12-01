"""Prompt templates and their registry (spec section 7)."""

from collections.abc import Callable
from dataclasses import dataclass

from nep_eval.data import Step
from nep_eval.diffs import unified_diff_text
from nep_eval.parsing import fence_for, frame


class ContextOverflow(Exception):
    """Raised when even the current file alone does not fit the token budget."""


@dataclass(frozen=True)
class RenderedPrompt:
    """A prompt ready to send to a generator.

    Attributes:
        text: The full prompt text.
        fence: The fence used for framing, needed later to parse the output.
        context_length_used: Number of kept diffs plus one (the current file).
        dropped_diffs: Number of oldest diffs removed to fit the budget.
    """

    text: str
    fence: str
    context_length_used: int
    dropped_diffs: int


@dataclass(frozen=True)
class PromptTemplate:
    """A named, versioned prompt renderer.

    Attributes:
        name: Registry name.
        version: Template version string.
        format: "completion" for plain text prompts.
        render: Called as render(visible, language, max_input_tokens, count_tokens).
    """

    name: str
    version: str
    format: str
    render: Callable[[list[Step], str, int, Callable[[str], int]], RenderedPrompt]


_INSTRUCTION = (
    "Predict the next version of the file. Write the complete next version between "
    "the fence lines. The file starts on the line after the opening fence. The single "
    "newline just before the closing fence is not part of the file."
)


def _render_text(current: str, diffs: list[str], fence: str, language: str) -> str:
    """Fills the basic_diffs_v1 template. The prompt ends with one newline."""
    if diffs:
        history = "\n\n".join(frame(d, fence, "diff") for d in diffs)
    else:
        history = "(none)"
    return (
        f"{_INSTRUCTION}\n\n"
        f"### Recent changes (oldest first)\n{history}\n\n"
        f"### Current file\n{frame(current, fence, language)}\n\n"
        f"### Next version\n{fence}{language}\n"
    )


def render_basic_diffs_v1(
    visible: list[Step],
    language: str,
    max_input_tokens: int,
    count_tokens: Callable[[str], int],
) -> RenderedPrompt:
    """Renders the current file plus as many recent diffs as fit the budget.

    Oldest diffs are dropped first. The fence is recomputed over only the texts
    that are kept, so dropped diffs never affect the framing.

    Each diff comes from diffs.unified_diff_text, which marks a missing final
    newline. Adding that marker changed the prompt text, but the version stays
    "1" because no results had been produced with the earlier text.

    Raises:
        ContextOverflow: If the prompt with zero diffs is still over budget.
    """
    texts = [step.files[0].content for step in visible]
    current = texts[-1]
    all_diffs = [unified_diff_text(texts[i], texts[i + 1], n=3) for i in range(len(texts) - 1)]

    for dropped in range(len(all_diffs) + 1):
        kept = all_diffs[dropped:]
        fence = fence_for([current] + kept)
        text = _render_text(current, kept, fence, language)
        if count_tokens(text) <= max_input_tokens:
            return RenderedPrompt(text, fence, len(kept) + 1, dropped)
    raise ContextOverflow(
        f"Current file alone needs more than {max_input_tokens} tokens."
    )


PROMPTS: dict[str, PromptTemplate] = {
    "basic_diffs_v1": PromptTemplate(
        "basic_diffs_v1", "1", "completion", render_basic_diffs_v1
    ),
}


def get_prompt(name: str) -> PromptTemplate:
    """Returns the registered template, or raises KeyError listing known names."""
    if name not in PROMPTS:
        raise KeyError(f"Unknown prompt {name!r}. Known prompts: {sorted(PROMPTS)}")
    return PROMPTS[name]
