"""The run fingerprint: a hash of every setting that determines model outputs (spec 7.6)."""

import dataclasses
import hashlib
import json

from nep_eval.anchors import ScheduledItem
from nep_eval.config import InferenceConfig
from nep_eval.prompts import get_prompt


def _canonical_json(value: object) -> str:
    """Returns JSON with sorted keys, so equal values always hash the same."""
    return json.dumps(value, sort_keys=True, ensure_ascii=False)


def _sha256_text(text: str) -> str:
    """Returns the hex SHA-256 of a UTF-8 string."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def fingerprint_inputs(
    config: InferenceConfig, dataset_sha: str, manifest_sha: str, schedule: list[ScheduledItem],
    dummy_sha: str | None,
) -> dict:
    """Collects every setting that determines model outputs (spec 7.6).

    batch_size, devices, max_attempts and expected_exceptions are left out on
    purpose: they may change on resume and are recorded per segment instead.
    """
    prompt = get_prompt(config.prompt)
    return {
        "dataset_sha": dataset_sha,
        # The manifest describes the dataset version and normalization, so a
        # changed manifest is a changed input even if the data file is equal.
        "manifest_sha": manifest_sha,
        "split": config.split,
        "split_policy": config.split_policy,
        "schedule_sha": _sha256_text(_canonical_json([dataclasses.asdict(s) for s in schedule])),
        "prompt_name": prompt.name,
        "prompt_version": prompt.version,
        "context_cap": config.context_cap,
        "max_input_tokens": config.max_input_tokens,
        "max_new_tokens": config.max_new_tokens,
        "num_candidates": config.num_candidates,
        "generation_seed": config.generation_seed,
        "model": dataclasses.asdict(config.model),
        "decoding": dataclasses.asdict(config.decoding),
        "dummy_sha": dummy_sha,
    }


def compute_fingerprint(
    config: InferenceConfig, dataset_sha: str, manifest_sha: str, schedule: list[ScheduledItem],
    dummy_sha: str | None,
) -> str:
    """Returns the SHA-256 of the canonical JSON of the fingerprint inputs.

    Args:
        config: The inference config.
        dataset_sha: SHA-256 of the dataset file.
        manifest_sha: SHA-256 of the dataset manifest file.
        schedule: The full schedule, in build_schedule order.
        dummy_sha: SHA-256 of the dummy outputs file, or None for other backends.
    """
    return _sha256_text(_canonical_json(
        fingerprint_inputs(config, dataset_sha, manifest_sha, schedule, dummy_sha)))
