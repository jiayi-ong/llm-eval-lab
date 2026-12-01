"""One inference worker: batches, retries at batch size 1, and observation records (spec 7.2, 7.5)."""

import dataclasses
import hashlib
import json
import time
import traceback
from pathlib import Path

from nep_eval.anchors import ScheduledItem, build_schedule, visible_steps
from nep_eval.config import InferenceConfig
from nep_eval.data import Trajectory
from nep_eval.generators import build_generator
from nep_eval.generators.base import GenerationRequest, Generator
from nep_eval.inference.inputs import check_config, load_selected
from nep_eval.inference.progress import append_line
from nep_eval.inference.work import WorkItem
from nep_eval.prompts import ContextOverflow, PromptTemplate, get_prompt
from nep_eval.provenance import cpu_rss_bytes
from nep_eval.store import append_records

# Every observation record has exactly these keys, so records of all statuses
# can be loaded into one table. Fields that do not apply are None.
RECORD_KEYS = (
    "run_id", "condition_id", "segment_id", "worker_id", "batch_id",
    "example_id", "candidate_index", "attempt_index", "status",
    "prompt_name", "prompt_version", "prompt_text", "fence", "context_length_used", "dropped_diffs",
    "raw_output", "prompt_token_count", "generated_token_ids", "generated_token_count",
    "stop_reason", "hit_max_new_tokens",
    "batch_size", "batch_latency_s", "batch_duration_s", "peak_memory", "cpu_rss_bytes",
    "error", "skip_reason",
)


def _sample_seed(generation_seed: int, example_id: str, candidate_index: int, attempt_index: int) -> int:
    """Derives a per-request seed, so sampled output does not depend on order or resume (spec 7.4)."""
    text = f"{generation_seed}:{example_id}:{candidate_index}:{attempt_index}"
    return int(hashlib.sha256(text.encode("utf-8")).hexdigest(), 16) % 2**31


def _file_name(segment_id: int, worker_id: int) -> str:
    """Returns the per segment and worker file stem, e.g. seg001-w00."""
    return f"seg{segment_id:03d}-w{worker_id:02d}"


def _start_generator(
    config: InferenceConfig, run_dir: Path, name: str, log_path: Path, worker_id: int,
    device: str, n_items: int,
) -> Generator:
    """Loads and warms up the generator, then writes the worker record and the first log line.

    Args:
        config: The inference config.
        run_dir: The run directory created by prepare_run.
        name: This worker's file stem, e.g. seg001-w00.
        log_path: This worker's log file.
        worker_id: This worker's index.
        device: "cpu" or "cuda:<i>".
        n_items: The number of work items this worker was given.

    Returns:
        The ready generator.
    """
    t = time.perf_counter()
    generator = build_generator(config.model, device)
    load_s = time.perf_counter() - t
    t = time.perf_counter()
    generator.warm_up()
    warm_up_s = time.perf_counter() - t
    worker_info = {**generator.device_info(), "tokenizer_identity": generator.tokenizer_identity,
                   "load_s": load_s, "warm_up_s": warm_up_s}
    (run_dir / "workers" / f"{name}.json").write_text(
        json.dumps(worker_info, ensure_ascii=False, indent=2), encoding="utf-8")
    append_line(log_path, f"worker {worker_id} on {device}: {n_items} items, load_s={load_s:.3f}")
    return generator


def _render_batch(
    batch: list[WorkItem],
    scheduled: dict[tuple[str, int], ScheduledItem],
    trajectories: dict[str, Trajectory],
    prompt: PromptTemplate,
    generator: Generator,
    config: InferenceConfig,
    base: dict,
) -> tuple[list[GenerationRequest], list[dict], list[dict]]:
    """Renders the prompt of every item in one batch.

    Args:
        batch: The work items of the batch.
        scheduled: The schedule, keyed by (example_id, candidate_index).
        trajectories: The selected trajectories, keyed by trajectory_id.
        prompt: The prompt to render.
        generator: The generator, used to count tokens.
        config: The inference config.
        base: The record fields shared by every record of the batch.

    Returns:
        (requests, prompt_fields, skipped). requests and prompt_fields hold one
        entry per rendered item, in the same order. skipped holds a finished
        "skipped" record for each item whose prompt did not fit.
    """
    skipped: list[dict] = []
    requests: list[GenerationRequest] = []
    prompt_fields: list[dict] = []
    for example_id, candidate_index, attempt_index in batch:
        item = scheduled[(example_id, candidate_index)]
        # Only steps up to the anchor are passed to rendering, so the target cannot leak (spec 7.1).
        visible = visible_steps(trajectories[item.trajectory_id], item.anchor_index, config.context_cap)
        identity = {"example_id": example_id, "candidate_index": candidate_index,
                    "attempt_index": attempt_index}
        try:
            rendered = prompt.render(visible, item.language, config.max_input_tokens,
                                     generator.count_tokens)
        except ContextOverflow:
            skipped.append({**base, **identity, "status": "skipped", "skip_reason": "context_overflow"})
            continue
        seed = (_sample_seed(config.generation_seed, example_id, candidate_index, attempt_index)
                if config.decoding.strategy == "sample" else None)
        requests.append(GenerationRequest(
            example_id=example_id, candidate_index=candidate_index, attempt_index=attempt_index,
            prompt_text=rendered.text, stop_string="\n" + rendered.fence,
            max_new_tokens=config.max_new_tokens, seed=seed, decoding=config.decoding))
        prompt_fields.append({**identity, "prompt_text": rendered.text, "fence": rendered.fence,
                              "context_length_used": rendered.context_length_used,
                              "dropped_diffs": rendered.dropped_diffs})
    return requests, prompt_fields, skipped


def _generate_batch(
    generator: Generator,
    requests: list[GenerationRequest],
    prompt_fields: list[dict],
    base: dict,
    expected: tuple[type[BaseException], ...],
    log_path: Path,
    batch_id: int,
) -> tuple[list[dict], list[WorkItem]]:
    """Runs one generate call and builds a completed or failed record per request.

    Args:
        generator: The generator.
        requests: The rendered requests (not empty).
        prompt_fields: The prompt fields of each request, in the same order.
        base: The record fields shared by every record of the batch.
        expected: Exception classes that fail the batch's items instead of the run.
        log_path: This worker's log file.
        batch_id: The batch index, for the log.

    Returns:
        (records, failed): one record per request, and the work items that failed.

    Raises:
        Exception: Any exception not in expected is logged and re-raised.
    """
    records: list[dict] = []
    failed: list[WorkItem] = []
    batch_fields = {"batch_size": len(requests)}
    try:
        generator.reset_peak_memory()
        generator.synchronize()
        t0 = time.perf_counter()
        results = generator.generate(requests)
        generator.synchronize()
        t1 = time.perf_counter()
    except expected as error:
        error_info = {"type": type(error).__name__, "message": str(error),
                      "stage": "generate", "traceback": traceback.format_exc()}
        batch_fields.update(peak_memory=generator.peak_memory(), cpu_rss_bytes=cpu_rss_bytes())
        for fields in prompt_fields:
            records.append({**base, **fields, **batch_fields, "status": "failed", "error": error_info})
            failed.append((fields["example_id"], fields["candidate_index"], fields["attempt_index"]))
    except Exception:
        append_line(log_path, f"batch {batch_id}: unexpected exception\n{traceback.format_exc()}")
        raise
    else:
        returned = [(r.example_id, r.candidate_index) for r in results]
        requested = [(r.example_id, r.candidate_index) for r in requests]
        assert returned == requested, f"generator returned keys {returned}, expected {requested}"
        batch_fields.update(batch_latency_s=t1 - t0, peak_memory=generator.peak_memory(),
                            cpu_rss_bytes=cpu_rss_bytes())
        for fields, result in zip(prompt_fields, results):
            records.append({**base, **fields, **dataclasses.asdict(result), **batch_fields,
                            "status": "completed"})
    return records, failed


def run_worker(
    config: InferenceConfig,
    run_dir: Path,
    items: list[WorkItem],
    segment_id: int,
    worker_id: int,
    device: str,
) -> None:
    """Generates the given work items and appends one record per attempt.

    This function rebuilds the data and the generator from the config, so it
    can run in a spawned child process. It lives at module level so that the
    spawn start method can import it.

    Args:
        config: The inference config.
        run_dir: The run directory created by prepare_run.
        items: (example_id, candidate_index, attempt_index) to generate, in order.
        segment_id: The current segment.
        worker_id: This worker's index, used in file names and records.
        device: "cpu" or "cuda:<i>".

    Raises:
        ValueError: On an invalid config (checked before the model is loaded).
        Exception: Any exception not in config.expected_exceptions is re-raised.
    """
    expected = check_config(config)
    name = _file_name(segment_id, worker_id)
    obs_path = run_dir / "observations" / f"{name}.jsonl"
    log_path = run_dir / "logs" / f"{name}.log"

    trajectories = {t.trajectory_id: t for t in load_selected(config)}
    scheduled = {(s.example_id, s.candidate_index): s
                 for s in build_schedule(list(trajectories.values()), config.context_cap, config.num_candidates)}
    prompt = get_prompt(config.prompt)
    generator = _start_generator(config, run_dir, name, log_path, worker_id, device, len(items))

    def run_batch(batch: list[WorkItem], batch_id: int) -> list[WorkItem]:
        """Renders, generates and saves one batch. Returns the items that failed."""
        t_start = time.perf_counter()
        base = {key: None for key in RECORD_KEYS}
        base.update(run_id=config.run_id, condition_id=config.condition_id, segment_id=segment_id,
                    worker_id=worker_id, batch_id=batch_id,
                    prompt_name=prompt.name, prompt_version=prompt.version)

        requests, prompt_fields, skipped = _render_batch(
            batch, scheduled, trajectories, prompt, generator, config, base)
        records: list[dict] = []
        failed: list[WorkItem] = []
        if requests:
            records, failed = _generate_batch(generator, requests, prompt_fields, base, expected,
                                              log_path, batch_id)
        records.extend(skipped)

        # The duration covers rendering through generation. The append itself
        # cannot be included in the lines it writes.
        duration = time.perf_counter() - t_start
        for record in records:
            record["batch_duration_s"] = duration
            assert set(record) == set(RECORD_KEYS), f"record keys differ: {sorted(set(record) ^ set(RECORD_KEYS))}"
        append_records(obs_path, records)
        append_line(log_path, f"batch {batch_id}: {len(requests) - len(failed)} completed, "
                              f"{len(failed)} failed, {len(skipped)} skipped, duration={duration:.3f}s")
        return failed

    # An item with attempt_index > 0 already failed in an earlier segment, so it
    # is a retry and runs at batch size 1 (spec 7.5) instead of in a normal batch.
    first_attempts = [item for item in items if item[2] == 0]
    retries: list[WorkItem] = [item for item in items if item[2] > 0]

    batch_id = 0
    for start in range(0, len(first_attempts), config.batch_size):
        failed = run_batch(first_attempts[start:start + config.batch_size], batch_id)
        retries.extend((example_id, candidate_index, attempt_index + 1)
                       for example_id, candidate_index, attempt_index in failed)
        batch_id += 1

    # Retry pass at batch size 1 (spec 7.5), so one bad request cannot fail its batch-mates again.
    for example_id, candidate_index, attempt in retries:
        while attempt < config.max_attempts:
            append_line(log_path, f"retry {example_id} candidate {candidate_index} attempt {attempt}")
            failed_again = run_batch([(example_id, candidate_index, attempt)], batch_id)
            batch_id += 1
            if not failed_again:
                break
            attempt += 1
    append_line(log_path, f"worker {worker_id} finished")
