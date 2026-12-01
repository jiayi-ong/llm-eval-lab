"""Inference orchestration: run creation, workers, retries, resume and progress (spec 7.2, 7.5-7.7).

A run directory holds a fixed schedule and append-only observation files. Every
(re)start is one segment. Remaining work is always recomputed from the saved
observations, so a run can be stopped at any point and resumed, even with a
different batch size or number of workers.
"""

import multiprocessing
import threading
import time
from pathlib import Path

from nep_eval.config import InferenceConfig
from nep_eval.inference.progress import emit_progress
from nep_eval.inference.run_dir import prepare_run
from nep_eval.inference.work import remaining_work, shard
from nep_eval.inference.worker import run_worker
from nep_eval.store import read_observations


def run_inference(config: InferenceConfig) -> Path:
    """Creates or resumes a run and generates all remaining work.

    One device runs the worker in this process. Several devices start one
    spawned process per device, each with a round-robin shard of the remaining
    work. A heartbeat thread prints progress while the workers run.

    Args:
        config: The inference config.

    Returns:
        The run directory.

    Raises:
        RuntimeError: If any spawned worker exits with a non-zero exit code.
    """
    run_dir, schedule, segment_id = prepare_run(config)
    records, _ = read_observations(run_dir / "observations")
    work = remaining_work(schedule, records, config.max_attempts)

    start = time.perf_counter()
    stop = threading.Event()

    def heartbeat() -> None:
        """Prints a progress line every progress_interval_s until stopped."""
        while not stop.wait(config.progress_interval_s):
            emit_progress(config, run_dir, schedule, segment_id, start)

    thread = threading.Thread(target=heartbeat, daemon=True)
    thread.start()
    try:
        if not work:
            pass  # nothing left; do not load a model just to idle
        elif len(config.devices) == 1:
            run_worker(config, run_dir, work, segment_id, 0, config.devices[0])
        else:
            context = multiprocessing.get_context("spawn")
            processes = [
                context.Process(target=run_worker, args=(config, run_dir, items, segment_id, w, device))
                for w, (device, items) in enumerate(zip(config.devices, shard(work, len(config.devices))))
            ]
            for process in processes:
                process.start()
            for process in processes:
                process.join()
            bad = [f"worker {w} ({config.devices[w]}) exitcode={p.exitcode}"
                   for w, p in enumerate(processes) if p.exitcode != 0]
            if bad:
                raise RuntimeError(f"inference workers failed: {bad}")
    finally:
        stop.set()
        thread.join()
    emit_progress(config, run_dir, schedule, segment_id, start)
    return run_dir
