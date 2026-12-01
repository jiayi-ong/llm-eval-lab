"""A lookup-table generator for tests and offline dry runs. It never imports torch."""

import json
import time
from pathlib import Path

from nep_eval.generators.base import GenerationRequest, GenerationResult


class DummyExpectedError(RuntimeError):
    """Stands in for a GPU out-of-memory error."""


class DummyGenerator:
    """Returns canned outputs keyed by (example_id, candidate_index).

    The same output is returned on every attempt. Each JSONL row is
    {"example_id", "candidate_index", "raw_output"} or
    {"example_id", "candidate_index", "raise": "expected"}, and may carry an
    optional "delay_s" used only to test the progress heartbeat.
    """

    tokenizer_identity = "dummy-char"

    def __init__(self, outputs_path: Path) -> None:
        self._rows: dict[tuple[str, int], dict] = {}
        for line in outputs_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            key = (row["example_id"], row["candidate_index"])
            if key in self._rows:
                raise ValueError(f"Duplicate dummy output key: {key}")
            self._rows[key] = row

    def count_tokens(self, text: str) -> int:
        """One character is one token."""
        return len(text)

    def warm_up(self) -> None:
        """Nothing to warm up."""

    def generate(self, requests: list[GenerationRequest]) -> list[GenerationResult]:
        """Look up each request. Any raise row fails the whole batch, like a GPU OOM."""
        rows = [self._rows[(r.example_id, r.candidate_index)] for r in requests]  # KeyError if missing
        if any("raise" in row for row in rows):
            raise DummyExpectedError("dummy expected error")
        results = []
        for request, row in zip(requests, rows):
            raw_output = row["raw_output"]
            results.append(GenerationResult(
                example_id=request.example_id,
                candidate_index=request.candidate_index,
                raw_output=raw_output,
                prompt_token_count=len(request.prompt_text),
                generated_token_ids=[ord(c) for c in raw_output],
                generated_token_count=len(raw_output),
                stop_reason="stop_string" if request.stop_string in raw_output else "eos",
                hit_max_new_tokens=False,
            ))
        delays = [row["delay_s"] for row in rows if "delay_s" in row]
        if delays:
            time.sleep(max(delays))
        return results

    def synchronize(self) -> None:
        """Nothing to synchronize."""

    def reset_peak_memory(self) -> None:
        """No memory counters."""

    def peak_memory(self) -> dict[str, int]:
        """No memory counters."""
        return {}

    def device_info(self) -> dict:
        """The dummy always runs on cpu."""
        return {"device": "cpu"}
