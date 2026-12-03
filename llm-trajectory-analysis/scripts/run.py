"""Runs one stage of an LLM-assisted trajectory analysis run (design 6.13).

The same command works on Windows and macOS, from any folder inside the repository:

    uv run python llm-trajectory-analysis/scripts/run.py --config llm-trajectory-analysis/configs/example.yaml --stage prepare

Stages, in order: prepare (no API calls), annotate (one call per sampled
trajectory; re-run to resume), synthesize (statistics and one summary call).
"""
import argparse
from pathlib import Path

from nep_traj_analysis.config import load_analysis_config
from nep_traj_analysis.run_files import run_paths, setup_logging
from nep_traj_analysis.stages import run_annotate, run_prepare, run_synthesize

STAGES = {"prepare": run_prepare, "annotate": run_annotate, "synthesize": run_synthesize}


def main(argv: list[str] | None = None) -> int:
    """Parses the arguments, sets up the run log and runs the chosen stage.

    Args:
        argv: Command-line arguments; None reads sys.argv.

    Returns:
        0 when the stage finished. Errors are raised, so the exit code is non-zero.
    """
    parser = argparse.ArgumentParser(description="LLM-assisted trajectory analysis of raw DECODE data.")
    parser.add_argument("--config", required=True, type=Path, help="the run config YAML")
    parser.add_argument("--stage", required=True, choices=list(STAGES), help="the stage to run")
    args = parser.parse_args(argv)
    config = load_analysis_config(args.config)
    log = setup_logging(run_paths(config).raw_dir)
    log.info(f"stage {args.stage}: run {config.run_id} ({args.config})")
    STAGES[args.stage](config)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
