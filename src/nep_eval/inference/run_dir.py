"""Run directory creation, resume verification and segments (spec 7.6)."""

import dataclasses
import json
import shutil
from pathlib import Path

from nep_eval.anchors import ScheduledItem, build_schedule
from nep_eval.config import InferenceConfig, save_config
from nep_eval.data import file_sha256
from nep_eval.inference.fingerprint import compute_fingerprint, fingerprint_inputs
from nep_eval.inference.inputs import check_config, load_selected
from nep_eval.inference.progress import append_line
from nep_eval.inference.work import remaining_work
from nep_eval.provenance import REPO_DIR, collect_provenance
from nep_eval.store import IntegrityError, append_records, read_jsonl, read_observations


def _verify_run_dir(run_dir: Path, fingerprint: str, inputs: dict, schedule_rows: list[dict]) -> None:
    """Checks that an existing run was made from the same inputs and schedule.

    Raises:
        IntegrityError: On a fingerprint or schedule mismatch. The message
            names the changed fingerprint inputs.
    """
    saved = json.loads((run_dir / "fingerprint.json").read_text(encoding="utf-8"))
    if saved["fingerprint"] != fingerprint:
        changed = sorted(k for k in inputs if saved["inputs"].get(k) != inputs[k])
        raise IntegrityError(f"fingerprint mismatch: changed inputs {changed}")
    saved_schedule, _ = read_jsonl(run_dir / "schedule.jsonl")
    if saved_schedule != schedule_rows:
        raise IntegrityError("fingerprint mismatch: saved schedule.jsonl differs from the recomputed schedule")


def _create_run_dir(
    config: InferenceConfig, run_dir: Path, fingerprint: str, inputs: dict, schedule_rows: list[dict]
) -> None:
    """Creates a new run directory with its config, manifest copy, fingerprint and schedule."""
    for sub in ("observations", "workers", "logs"):
        (run_dir / sub).mkdir(parents=True)
    save_config(config, run_dir / "run_config.yaml")
    # A copy keeps the dataset description with the run, next to its sha in the fingerprint.
    shutil.copyfile(Path(config.manifest_path), run_dir / "manifest.yaml")
    (run_dir / "fingerprint.json").write_text(
        json.dumps({"fingerprint": fingerprint, "inputs": inputs}, ensure_ascii=False, indent=2),
        encoding="utf-8")
    append_records(run_dir / "schedule.jsonl", schedule_rows)
    (run_dir / "segments.jsonl").touch()


def prepare_run(config: InferenceConfig) -> tuple[Path, list[ScheduledItem], int]:
    """Creates or verifies the run directory and starts a new segment.

    Steps (spec 7.6): build the schedule; create the run files, or check the
    fingerprint and saved schedule of an existing run; read the observations;
    compute the remaining work; append a segment line.

    Args:
        config: The inference config.

    Returns:
        (run_dir, schedule, segment_id).

    Raises:
        ValueError: On an invalid config, before anything is written.
        IntegrityError: On a fingerprint or schedule mismatch, or damaged observations.
    """
    check_config(config)
    run_dir = Path(config.output_root) / "runs" / config.run_id
    schedule = build_schedule(load_selected(config), config.context_cap, config.num_candidates)
    schedule_rows = [dataclasses.asdict(s) for s in schedule]

    dataset_sha = file_sha256(Path(config.dataset_path))
    manifest_sha = file_sha256(Path(config.manifest_path))
    dummy_sha = None
    if config.model.backend == "dummy":
        assert config.model.dummy_outputs_path is not None, "the dummy backend needs model.dummy_outputs_path"
        dummy_sha = file_sha256(Path(config.model.dummy_outputs_path))
    inputs = fingerprint_inputs(config, dataset_sha, manifest_sha, schedule, dummy_sha)
    fingerprint = compute_fingerprint(config, dataset_sha, manifest_sha, schedule, dummy_sha)

    if run_dir.exists():
        _verify_run_dir(run_dir, fingerprint, inputs, schedule_rows)
    else:
        _create_run_dir(config, run_dir, fingerprint, inputs, schedule_rows)

    records, truncated_files = read_observations(run_dir / "observations")
    segments, _ = read_jsonl(run_dir / "segments.jsonl")
    segment_id = len(segments)
    if truncated_files:
        # Spec 7.6: an interrupted last write is reported and ignored; the file is left untouched.
        line = f"[resume] run={config.run_id} seg={segment_id} ignored truncated tail in {truncated_files}"
        print(line, flush=True)
        append_line(run_dir / "logs" / "progress.log", line)

    work = remaining_work(schedule, records, config.max_attempts)
    segment = {**collect_provenance(REPO_DIR), "batch_size": config.batch_size,
               "devices": config.devices, "n_items": len(work), "truncated_files": truncated_files}
    append_records(run_dir / "segments.jsonl", [segment])
    return run_dir, schedule, segment_id
