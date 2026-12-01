"""Log lines and heartbeat progress lines (spec 7.7)."""

import time
from pathlib import Path

from nep_eval.anchors import ScheduledItem
from nep_eval.config import InferenceConfig
from nep_eval.inference.work import remaining_work
from nep_eval.store import read_observations


def append_line(path: Path, line: str) -> None:
    """Appends one line of text to a log file."""
    with path.open("a", encoding="utf-8") as f:
        f.write(line + "\n")


def _progress_line(
    config: InferenceConfig, run_dir: Path, schedule: list[ScheduledItem], segment_id: int, start: float
) -> str:
    """Builds one heartbeat line from the observation files.

    Counts are over the whole run. A key counts as failed only if it has failed
    records and no completed record. The rate uses completed records of this
    segment only. A truncated tail from an in-progress write is ignored.
    """
    records, _ = read_observations(run_dir / "observations")
    completed = {(r["example_id"], r["candidate_index"]) for r in records if r["status"] == "completed"}
    skipped = {(r["example_id"], r["candidate_index"]) for r in records if r["status"] == "skipped"}
    failed = {(r["example_id"], r["candidate_index"]) for r in records if r["status"] == "failed"} - completed
    remaining = len(remaining_work(schedule, records, config.max_attempts))
    completed_this_segment = sum(1 for r in records if r["status"] == "completed" and r["segment_id"] == segment_id)
    elapsed = time.perf_counter() - start
    rate = completed_this_segment / elapsed if elapsed > 0 else 0.0
    return (f"[progress] run={config.run_id} seg={segment_id} elapsed={elapsed:.1f}s "
            f"scheduled={len(schedule)} completed={len(completed)} failed={len(failed)} "
            f"skipped={len(skipped)} remaining={remaining} rate={rate:.3f} ex/s")


def emit_progress(
    config: InferenceConfig, run_dir: Path, schedule: list[ScheduledItem], segment_id: int, start: float
) -> None:
    """Prints one heartbeat line and appends it to logs/progress.log."""
    line = _progress_line(config, run_dir, schedule, segment_id, start)
    print(line, flush=True)
    append_line(run_dir / "logs" / "progress.log", line)
