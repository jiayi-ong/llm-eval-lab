"""Request, result and protocol shared by all text generators."""

from dataclasses import dataclass
from typing import Protocol

from nep_eval.config import DecodingConfig


@dataclass(frozen=True)
class GenerationRequest:
    """One prompt to complete, for one candidate and one attempt."""

    example_id: str
    candidate_index: int
    attempt_index: int
    prompt_text: str
    stop_string: str
    max_new_tokens: int
    seed: int | None
    decoding: DecodingConfig


@dataclass(frozen=True)
class GenerationResult:
    """The raw model output for one request, with token accounting."""

    example_id: str
    candidate_index: int
    raw_output: str
    prompt_token_count: int
    generated_token_ids: list[int]
    generated_token_count: int
    stop_reason: str
    hit_max_new_tokens: bool


class Generator(Protocol):
    """What the inference runner needs from a model backend."""

    tokenizer_identity: str

    def count_tokens(self, text: str) -> int:
        """Return the number of tokens in the text."""
        ...

    def warm_up(self) -> None:
        """Run any one-time setup before timing starts."""
        ...

    def generate(self, requests: list[GenerationRequest]) -> list[GenerationResult]:
        """Return one result per request, in request order."""
        ...

    def synchronize(self) -> None:
        """Wait for pending device work so timings are honest."""
        ...

    def reset_peak_memory(self) -> None:
        """Reset the peak memory counters."""
        ...

    def peak_memory(self) -> dict[str, int]:
        """Return peak memory in bytes since the last reset."""
        ...

    def device_info(self) -> dict:
        """Return a description of the device, for the run record."""
        ...
