"""The three stages of a run: prepare, annotate and synthesize (design 6.3, 6.9 and 6.10).

Each stage composes the step modules in order, logs one line per step, and
writes only to its own run folders. Stages fail fast when their inputs are
missing and never overwrite another stage's outputs.

The annotate and synthesize stages import `request` (and so anthropic) inside
the function, so that prepare runs without the optional `llm` extra.
"""
import hashlib
import logging
import time
from collections import Counter
from datetime import datetime, timezone

import pandas as pd

from nep_eval.store import append_records, read_jsonl
from nep_traj_analysis import prompts
from nep_traj_analysis.annotations import build_tables, check_response
from nep_traj_analysis.config import TrajectoryAnalysisConfig
from nep_traj_analysis.decode import add_parsed_columns, build_trajectory, load_dataset, order_rows
from nep_traj_analysis.measures import FORMAT_RULES_VERSION, group_measures, snapshot_table, transition_table
from nep_traj_analysis.reports import render_trajectory_report
from nep_traj_analysis.run_files import (
    LOGGER_NAME, METADATA_FILE, RunPaths, assert_aggregate_only, build_metadata, check_resume_config, read_csv,
    read_metadata, resolve, run_paths, set_stage, write_csv, write_metadata, write_text,
)
from nep_traj_analysis.runner import FINAL_STATUSES, WorkItem, latest_by_group, run_calls
from nep_traj_analysis.sampling import draw_sample, eligibility
from nep_traj_analysis.statistics import (
    POINTS_TABLE, boundary_features, boundary_points, cost_summary, coverage, formatting_aspects, formatting_rules,
    outcome_relations, recommendation_actions, reversals, segment_sizes, tag_frequencies, uncertainty,
)
from nep_traj_analysis.synthesis import (
    REPORT_FILE, SYNTHESIS_FIELDS, render_cross_report, render_synthesis, trajectory_summaries,
)
from nep_traj_analysis.validation import VALIDATION_VERSION, column_profile, is_missing_id, summarize, validate

VOCABULARY_VERSION = "provisional_v0"
LLM_TABLES = ("contexts", "segments", "links", "annotations", "recommendations")


def _now() -> str:
    """The current UTC time in ISO format."""
    return datetime.now(timezone.utc).isoformat()


class _Step:
    """Logs "<name>: <message> (<seconds> s)" for one prepare step."""

    def __init__(self, log: logging.Logger) -> None:
        self.log, self.start = log, time.monotonic()

    def done(self, name: str, message: str) -> None:
        self.log.info(f"{name}: {message} ({time.monotonic() - self.start:.1f} s)")
        self.start = time.monotonic()


def run_prepare(config: TrajectoryAnalysisConfig) -> RunPaths:
    """Runs stage prepare: load, validate, order, measure, sample, tabulate and render prompts.

    No API call is made. Running prepare alone with coverage_ratio 1.0 gives
    the deterministic tables for every eligible group at no cost.

    Args:
        config: The run config.

    Returns:
        The run's folders.

    Raises:
        FileExistsError: If either folder already holds a prepared run.
    """
    paths = run_paths(config)
    for folder in (paths.raw_dir, paths.results_dir):
        if (folder / METADATA_FILE).exists():
            raise FileExistsError(f"{folder} already holds a prepared run; use a new run_id")
    log = logging.getLogger(LOGGER_NAME)
    step = _Step(log)

    df, dataset = load_dataset(resolve(config.dataset_dir))
    # The metadata is committable, so it records the folder as configured (usually relative to the
    # repository), not the resolved absolute path, which would carry the local user name.
    dataset = {**dataset, "dir": config.dataset_dir}
    df, reprs = add_parsed_columns(df)
    profile = column_profile(df, reprs)
    assert_aggregate_only(profile, "columns")
    write_csv(paths.raw_dir / "columns.csv", profile)
    write_csv(paths.results_dir / "columns.csv", profile)
    step.done("load", f"{len(df):,} rows from {len(dataset['files'])} files; timestamps {reprs}")

    flags = validate(df, reprs)
    write_csv(paths.raw_dir / "validation_flags.csv", flags)
    valid_group = ~is_missing_id(df["outcome_completion_id"])
    n_groups = df.loc[valid_group, "outcome_completion_id"].nunique()
    summary = summarize(flags, len(df), n_groups, population="all")
    assert_aggregate_only(summary, "validation_summary")
    write_csv(paths.results_dir / "validation_summary.csv", summary)
    severity = flags["severity"].value_counts().to_dict()
    step.done("validate", f"{len(df):,} rows, {severity.get('error', 0)} errors, "
                          f"{severity.get('warning', 0)} warnings")

    rows = order_rows(df, valid_group)
    groups = draw_sample(eligibility(group_measures(rows, flags), config.sampling), config.sampling)
    write_csv(paths.raw_dir / "groups.csv", groups)
    sampled_ids = set(groups.loc[groups["sampled"], "group_id"])
    step.done("sample", f"{len(groups):,} groups, {int(groups['eligible'].sum()):,} eligible, "
                        f"{len(sampled_ids):,} sampled")

    sampled_rows = rows[rows["outcome_completion_id"].isin(sampled_ids)]
    write_csv(paths.raw_dir / "snapshots.csv", snapshot_table(sampled_rows))
    write_csv(paths.raw_dir / "transitions.csv", transition_table(sampled_rows))
    step.done("tables", f"snapshots and transitions for {len(sampled_ids):,} sampled groups")

    spec = prompts.load_prompt(config.llm.trajectory_prompt)
    synthesis_spec = prompts.load_prompt(config.llm.synthesis_prompt)
    n_chars = 0
    for _, group_rows in sampled_rows.groupby("outcome_completion_id", sort=True):
        trajectory = build_trajectory(group_rows)
        text = prompts.render_trajectory(spec, trajectory)
        write_text(paths.raw_dir / "prompts" / f"{trajectory.file_key}.txt", text)
        n_chars += len(text)
    step.done("prompts", f"{len(sampled_ids):,} written, {n_chars:,} characters in total")

    versions = {
        "validation": VALIDATION_VERSION,
        "format_rules": FORMAT_RULES_VERSION,
        "vocabularies": VOCABULARY_VERSION,
        "prompts": {spec.name: spec.sha256, synthesis_spec.name: synthesis_spec.sha256},
    }
    write_metadata(paths, build_metadata(config, dataset, versions))
    reasons = Counter(r for value in groups["drop_reason"] for r in value.split(";") if r)
    sampled_by_stratum = groups[groups["sampled"]].groupby("stratum").size().to_dict()
    set_stage(paths, "prepare", {
        "finished_utc": _now(),
        "n_rows": len(df),
        "n_groups": len(groups),
        "n_eligible": int(groups["eligible"].sum()),
        "dropped_by_reason": dict(reasons),
        "sampled_by_stratum": {str(k): int(v) for k, v in sampled_by_stratum.items()},
        "flags_by_severity": {str(k): int(v) for k, v in severity.items()},
        "n_prompt_chars": n_chars,
    })
    log.info(f"prepare done: sampled per stratum {sampled_by_stratum}")
    return paths


def _load_prepared(config: TrajectoryAnalysisConfig, prompt_name: str) -> tuple[RunPaths, dict, prompts.PromptSpec]:
    """Checks that prepare ran with the same config and prompt, and returns its metadata and the prompt.

    Raises:
        FileNotFoundError: If prepare has not run.
        ValueError: If the config or the prompt changed since prepare.
    """
    paths = run_paths(config)
    if not (paths.raw_dir / METADATA_FILE).exists():
        raise FileNotFoundError(f"{paths.raw_dir} has no prepared run; run the prepare stage first")
    metadata = read_metadata(paths)
    check_resume_config(metadata["config"], config)
    spec = prompts.load_prompt(prompt_name)
    if spec.sha256 != metadata["versions"]["prompts"][prompt_name]:
        raise ValueError(f"prompt {prompt_name} changed since prepare (hash mismatch); "
                         "a released prompt is never edited: give the change a new name and a new run")
    return paths, metadata, spec


def _write_annotation_outputs(paths: RunPaths, records: list[dict], base: dict) -> None:
    """Rebuilds the five LLM tables and every per-trajectory report from all records.

    These files are derived entirely from responses.jsonl, so they are
    regenerated in full after each session.
    """
    groups = read_csv(paths.raw_dir / "groups.csv")
    sampled = groups[groups["sampled"]]
    tables = build_tables(records, {g: {**base, "group_id": g} for g in sampled["group_id"]})
    for name in LLM_TABLES:
        write_csv(paths.raw_dir / f"llm_{name}.csv", tables[name])
    flags = read_csv(paths.raw_dir / "validation_flags.csv")
    transitions = read_csv(paths.raw_dir / "transitions.csv")
    latest = latest_by_group(records)
    for group in sampled.to_dict("records"):
        text = render_trajectory_report(group, flags, transitions, tables, latest.get(group["group_id"]))
        write_text(paths.raw_dir / "reports" / f"{group['file_key']}.md", text)


def run_annotate(config: TrajectoryAnalysisConfig, client: object = None) -> None:
    """Runs stage annotate: one checked call per sampled trajectory, then tables and reports.

    The saved prompt files are sent byte for byte, so what was inspected after
    prepare is exactly what the model sees. Re-running continues where the
    last session stopped (design 6.9).

    Args:
        config: The run config; it must equal the prepared one except for pacing fields.
        client: An API client; None creates the real one from the config.
    """
    from nep_traj_analysis import request

    log = logging.getLogger(LOGGER_NAME)
    paths, metadata, spec = _load_prepared(config, config.llm.trajectory_prompt)
    if client is None:
        client = request.make_client(config.llm)

    groups = read_csv(paths.raw_dir / "groups.csv")
    snapshots = read_csv(paths.raw_dir / "snapshots.csv")
    n_snapshots = snapshots.groupby("group_id").size().to_dict()
    outcome_ids = snapshots.dropna(subset=["outcome_variant_id"]).groupby("group_id")["outcome_variant_id"].agg(set)
    items = []
    for group in groups[groups["sampled"]].to_dict("records"):
        prompt_path = paths.raw_dir / "prompts" / f"{group['file_key']}.txt"
        # Read as bytes: read_text would turn CRLF inside the code into LF.
        user_text = prompt_path.read_bytes().decode("utf-8")
        # The trajectory schema compiles to a grammar larger than the API allows, so the API
        # cannot enforce it; it goes in the system prompt and call_model checks each answer.
        params = {**request.build_params(spec, user_text, config.llm, api_schema=False),
                  "_file_key": group["file_key"]}
        items.append(WorkItem(group["group_id"], params))

    def call_fn(work: WorkItem) -> dict:
        params = {k: v for k, v in work.params.items() if k != "_file_key"}
        record = request.call_model(client, params, config.llm.prices_usd_per_mtok, spec.schema)
        record.update(prompt_name=spec.name, prompt_sha=spec.sha256)
        if record["status"] == "ok":
            try:
                reasons = check_response(record["parsed"], n_snapshots[work.group_id],
                                         outcome_ids.get(work.group_id, set()))
            except (KeyError, TypeError) as exc:
                reasons = [f"answer does not follow the schema: {exc!r}"]
            if reasons:
                record.update(status="invalid_output", error_message="; ".join(reasons))
        return record

    started = _now()
    responses_path = paths.raw_dir / "responses.jsonl"
    result = run_calls(items, call_fn, responses_path, concurrency=config.llm.concurrency,
                       max_attempts=config.llm.max_attempts, max_cost_usd=config.llm.max_cost_usd,
                       progress_interval_s=config.llm.progress_interval_s, session_id=started, log=log)
    records = read_jsonl(responses_path)[0] if responses_path.exists() else []
    base = {"run_id": config.run_id, "prompt_name": spec.name, "prompt_sha": spec.sha256}
    _write_annotation_outputs(paths, records, base)

    section = metadata["stages"].get("annotate", {"sessions": []})
    section["sessions"].append({"started_utc": started, "finished_utc": _now(), "calls": result["calls"],
                                "cost_usd": result["cost_usd"], "stopped_by": result["stopped_by"]})
    section["status_counts"] = dict(Counter(r["status"] for r in latest_by_group(records).values()))
    section["total_cost_usd"] = sum(r.get("cost_usd") or 0.0 for r in records)
    set_stage(paths, "annotate", section)
    log.info(f"annotate done: {section['status_counts']}, total cost ${section['total_cost_usd']:.2f}")



def _statistics(paths: RunPaths, groups: pd.DataFrame, records: list[dict]) -> dict[str, pd.DataFrame]:
    """Computes every aggregate table of design 6.10 step 1, in report order.

    The validation summary keeps prepare's "all" rows and adds the same rates
    restricted to the sampled groups. Dataset-level flags apply to every
    population, so they are kept in the sampled one.
    """
    raw = paths.raw_dir
    snapshots = read_csv(raw / "snapshots.csv")
    transitions = read_csv(raw / "transitions.csv")
    flags = read_csv(raw / "validation_flags.csv")
    tables = {name: read_csv(raw / f"llm_{name}.csv") for name in LLM_TABLES}
    latest = latest_by_group(records)
    ok = {g for g, r in latest.items() if r["status"] == "ok"}

    sampled = groups[groups["sampled"]]
    in_sample = flags["group_id"].isin(set(sampled["group_id"])) | (flags["scope"] == "dataset")
    sampled_summary = summarize(flags[in_sample], int(sampled["n_rows"].sum()), len(sampled), population="sampled")
    saved_summary = read_csv(paths.results_dir / "validation_summary.csv")
    all_summary = saved_summary[saved_summary["population"] == "all"]
    return {
        "coverage": coverage(groups, latest),
        "validation_summary": pd.concat([all_summary, sampled_summary], ignore_index=True),
        "segment_sizes": segment_sizes(tables["segments"], ok),
        "tag_frequencies": tag_frequencies(tables["annotations"], transitions, snapshots, groups, ok),
        "reversals": reversals(tables["links"], ok),
        "boundary_features": boundary_features(transitions, tables["links"], ok),
        "formatting_rules": formatting_rules(transitions, tables["annotations"], groups, ok),
        "formatting_aspects": formatting_aspects(tables["annotations"], transitions, ok),
        "outcome_relations": outcome_relations(tables["annotations"], snapshots, groups, ok),
        "recommendation_actions": recommendation_actions(tables["recommendations"], ok),
        "uncertainty": uncertainty(tables),
        "cost_summary": cost_summary(records),
    }


def run_synthesize(config: TrajectoryAnalysisConfig, client: object = None) -> None:
    """Runs stage synthesize: aggregate tables, one synthesis call, and the cross-trajectory report.

    The tables are written before the call, so they exist even if the call
    fails. A saved final answer is reused when the synthesis input is
    byte-identical, so deleting the report and re-running costs nothing; a
    changed input (for example after annotate filled gaps) makes a new call.
    A prompt larger than the model's context window is rejected by the API,
    and that error stops the stage.

    Args:
        config: The run config; it must equal the prepared one except for pacing fields.
        client: An API client; None creates the real one from the config when a call is needed.

    Raises:
        FileExistsError: If the report already exists.
        FileNotFoundError: If the annotate stage has not run.
    """
    from nep_traj_analysis import request

    log = logging.getLogger(LOGGER_NAME)
    paths, metadata, spec = _load_prepared(config, config.llm.synthesis_prompt)
    report_path = paths.results_dir / REPORT_FILE
    if report_path.exists():
        raise FileExistsError(f"{report_path} already exists; delete it to re-run synthesize")
    if "annotate" not in metadata["stages"]:
        raise FileNotFoundError(f"{paths.raw_dir} has no annotate results; run the annotate stage first")

    groups = read_csv(paths.raw_dir / "groups.csv")
    responses_path = paths.raw_dir / "responses.jsonl"
    records = read_jsonl(responses_path)[0] if responses_path.exists() else []
    stats = _statistics(paths, groups, records)
    for name, df in stats.items():
        assert_aggregate_only(df, name)
        write_csv(paths.results_dir / f"{name}.csv", df)
    log.info(f"statistics: {len(stats)} tables written to {paths.results_dir}")

    latest = latest_by_group(records)
    ok = {g for g, r in latest.items() if r["status"] == "ok"}
    tables = {name: read_csv(paths.raw_dir / f"llm_{name}.csv") for name in LLM_TABLES}
    # Written apart from stats, so the per-transition rows never enter the synthesis prompt or the report.
    points = boundary_points(read_csv(paths.raw_dir / "transitions.csv"), tables["links"], ok)
    assert_aggregate_only(points, POINTS_TABLE)
    write_csv(paths.results_dir / f"{POINTS_TABLE}.csv", points)
    log.info(f"{POINTS_TABLE}: {len(points)} labelled transitions written to {paths.results_dir}")
    user_text = render_synthesis(spec, stats, trajectory_summaries(tables, groups, ok))
    write_text(paths.raw_dir / "synthesis_prompt.txt", user_text)
    input_sha = hashlib.sha256(user_text.encode("utf-8")).hexdigest()

    synthesis_path = paths.raw_dir / "synthesis_responses.jsonl"
    previous = read_jsonl(synthesis_path)[0] if synthesis_path.exists() else []
    reusable = [r for r in previous if r["status"] in FINAL_STATUSES and r.get("input_sha256") == input_sha]
    record: dict | None = None
    if not ok:
        # Nothing to interpret: the report's interpretation sections read "unknown" and no money is spent.
        log.warning("synthesis: no trajectory has a valid answer; no synthesis call is made")
    elif reusable:
        record = reusable[-1]
        log.info(f"synthesis: reusing the saved {record['status']} answer for the same input")
    else:
        if client is None:
            client = request.make_client(config.llm)
        log.info(f"synthesis: calling {config.llm.model} with {len(user_text):,} characters")
        params = request.build_params(spec, user_text, config.llm, api_schema=True)   # this schema compiles
        record = request.call_model(client, params, config.llm.prices_usd_per_mtok, spec.schema)
        missing = [field for field, _ in SYNTHESIS_FIELDS if record["status"] == "ok" and field not in record["parsed"]]
        if missing:
            record.update(status="invalid_output", error_message=f"missing fields: {', '.join(missing)}")
        record.update(prompt_name=spec.name, prompt_sha=spec.sha256, input_sha256=input_sha,
                      attempt_index=len(previous))
        append_records(synthesis_path, [record])

    file_keys = dict(zip(groups.loc[groups["sampled"], "group_id"], groups.loc[groups["sampled"], "file_key"]))
    write_text(report_path, render_cross_report(metadata, stats, record, file_keys))
    status = record["status"] if record else "not attempted"
    set_stage(paths, "synthesize", {
        "finished_utc": _now(),
        "status": status,
        "reused_response": record is not None and bool(reusable),
        "cost_usd": record.get("cost_usd") if record else 0.0,
        "n_ok_groups": len(ok),
        "n_prompt_chars": len(user_text),
    })
    log.info(f"synthesize done: status {status}, report {report_path}")
