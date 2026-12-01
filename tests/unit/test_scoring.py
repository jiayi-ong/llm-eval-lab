"""Tests for the scoring pipeline.

Fixture facts used below, derived by hand from tests/unit/data/infer_trajs.jsonl:
- t1 has states s0 = "a = 1\\n", s1 = "a = 1\\nb = 2\\n", s2 = "a = 1\\nb = 3\\n".
  Anchor t1:0 has available_follow_up 2 and anchor t1:1 has available_follow_up 1.
- t2 has 2 states, so its only anchor t2:0 has available_follow_up 1. Its prompt
  overflows max_input_tokens=600, so t2:0 is always skipped.
- Default dummy run (make_config): t1:0 c0 outputs s1 + "\\n```", which parses to s1.
  Against current s0 that is one insert block at [1, 1) with payload "b = 2\\n",
  equal to the single reference block, so match_credit = 1.0, jaccard = 1.0,
  work_needed = 1, work_remaining = 0, em_h1 = 1, and em_h2 = 0 (s1 != s2).
- Custom dummy run (num_candidates=1): t1:0 c0 raises on both attempts, so it is
  failed with 2 attempts. t1:1 c0 outputs s2 without a closing fence, so it is
  invalid ("unterminated"). Its reference is one replace block [1, 2) with payload
  "b = 3\\n" (6 characters); work_needed = 2 (one line removed, one added).
"""

import dataclasses
import hashlib
import json
from pathlib import Path

import pandas as pd
import pytest

from nep_eval.anchors import ScheduledItem
from nep_eval.config import ScoringConfig
from nep_eval.inference.main import run_inference
from nep_eval.parsing import parse_fenced_v1
from nep_eval.scoring.columns import BLOCK_COLUMNS, example_columns
from nep_eval.scoring.main import run_scoring
from nep_eval.scoring.resolve import resolve_items
from nep_eval.scoring.rows import output_before_stop
from nep_eval.store import IntegrityError, read_jsonl
from test_inference import DATA, make_config


def scoring_config(tmp_path: Path, run_dir: Path, **overrides: object) -> ScoringConfig:
    """Builds a scoring config for a run directory, writing under tmp_path."""
    config = ScoringConfig(
        processing_id="p1", output_root=str(tmp_path / "out"), run_dir=str(run_dir),
        dataset_path=str(DATA / "infer_trajs.jsonl"), predictions="model", parser="fenced_v1",
        candidate_policy="first", em_horizons=[1, 2],
    )
    return dataclasses.replace(config, **overrides)  # type: ignore[arg-type]


def custom_run(tmp_path: Path) -> Path:
    """Runs inference with a dummy that gives one failed and one invalid row."""
    dummy = tmp_path / "dummy.jsonl"
    rows = [
        {"example_id": "t1:0", "candidate_index": 0, "raise": "expected"},
        {"example_id": "t1:1", "candidate_index": 0, "raw_output": "a = 1\nb = 3\n"},
        {"example_id": "t2:0", "candidate_index": 0, "raw_output": "unused\n```"},
    ]
    dummy.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    base = make_config(tmp_path)
    model = dataclasses.replace(base.model, dummy_outputs_path=str(dummy))
    return run_inference(dataclasses.replace(base, num_candidates=1, model=model))


def item(example_id: str) -> ScheduledItem:
    """Builds a minimal scheduled item for resolve_items tests."""
    return ScheduledItem(example_id, 0, "t", None, "python", 0, 2, 1, 1, 1)


def test_resolve_statuses() -> None:
    """Hand records give one key each of completed, failed, skipped and missing."""
    schedule = [item("c"), item("f"), item("s"), item("m")]
    error = {"type": "OOM", "message": "boom", "stage": "generate", "traceback": ""}
    records = [
        {"example_id": "c", "candidate_index": 0, "status": "failed", "error": error},
        {"example_id": "c", "candidate_index": 0, "status": "completed", "error": None},
        {"example_id": "f", "candidate_index": 0, "status": "failed",
         "error": {**error, "message": "first"}},
        {"example_id": "f", "candidate_index": 0, "status": "failed", "error": error},
        {"example_id": "s", "candidate_index": 0, "status": "skipped", "error": None,
         "skip_reason": "context_overflow"},
    ]
    resolved = resolve_items(schedule, records)
    assert resolved[("c", 0)]["generation_status"] == "completed"
    assert resolved[("c", 0)]["attempts"] == 2
    assert resolved[("c", 0)]["record"] is records[1]
    assert resolved[("f", 0)] == {"generation_status": "failed", "attempts": 2,
                                  "failure_reason": "OOM: boom", "record": None,
                                  "last_failed_record": records[3]}
    assert resolved[("c", 0)]["last_failed_record"] is None  # completed wins over failed
    assert resolved[("s", 0)]["generation_status"] == "skipped"
    assert resolved[("s", 0)]["record"] is records[4]
    assert resolved[("s", 0)]["failure_reason"] == "context_overflow"
    assert resolved[("m", 0)] == {"generation_status": "missing", "attempts": 0,
                                  "failure_reason": None, "record": None,
                                  "last_failed_record": None}


def test_resolve_integrity_errors() -> None:
    """An unscheduled key and two completed records both raise."""
    with pytest.raises(IntegrityError, match="unscheduled"):
        resolve_items([item("a")], [{"example_id": "x", "candidate_index": 0, "status": "completed"}])
    twice = [{"example_id": "a", "candidate_index": 0, "status": "completed"}] * 2
    with pytest.raises(IntegrityError, match="two completed"):
        resolve_items([item("a")], twice)


def test_valid_row_values(tmp_path: Path) -> None:
    """The valid t1:0 row and its blocks have the hand-derived values."""
    out = run_scoring(scoring_config(tmp_path, run_inference(make_config(tmp_path))))
    examples = pd.read_parquet(out / "examples.parquet").set_index("example_id")
    row = examples.loc["t1:0"]
    assert row["generation_status"] == "completed" and row["parse_status"] == "valid"
    assert row["predicted_state"] == "a = 1\nb = 2\n"
    assert row["em_h1"] == 1 and row["em_h1_status"] == "ok"
    assert row["em_h2"] == 0 and row["em_h2_status"] == "ok"
    assert row["jaccard"] == 1.0 and row["match_credit"] == 1.0
    assert row["n_pred_blocks"] == 1 and row["n_ref_blocks"] == 1
    assert row["work_needed"] == 1 and row["work_remaining"] == 0
    assert row["condition_id"] == "c1" and row["run_id"] == "r1"
    blocks = pd.read_parquet(out / "blocks.parquet")
    t10 = blocks[blocks["example_id"] == "t1:0"].sort_values("side")
    assert t10["side"].tolist() == ["pred", "ref"]
    assert t10["op"].tolist() == ["insert", "insert"]
    assert t10["start"].tolist() == [1, 1] and t10["end"].tolist() == [1, 1]
    assert t10["payload_len"].tolist() == [6, 6]
    assert t10["matched_index"].tolist() == [0, 0] and t10["q"].tolist() == [1.0, 1.0]


def test_invalid_row_has_null_quality_columns(tmp_path: Path) -> None:
    """An unterminated output is invalid; its quality columns are null but reference ones are filled."""
    out = run_scoring(scoring_config(tmp_path, custom_run(tmp_path)))
    examples = pd.read_parquet(out / "examples.parquet").set_index("example_id")
    row = examples.loc["t1:1"]
    assert row["parse_status"] == "invalid" and row["parse_reason"] == "unterminated"
    assert not row["is_valid"]
    for column in ["predicted_state", "jaccard", "n_pred_blocks", "match_credit", "work_remaining"]:
        assert pd.isna(row[column]), column
    assert row["n_ref_blocks"] == 1 and row["work_needed"] == 2
    assert row["em_h1"] == 0 and row["em_h1_status"] == "ok"

    failed = examples.loc["t1:0"]
    assert failed["generation_status"] == "failed" and failed["attempts"] == 2
    assert failed["failure_reason"] == "DummyExpectedError: dummy expected error"
    assert failed["parse_status"] == "no_prediction"
    assert failed["parse_reason"] == "DummyExpectedError: dummy expected error"
    assert pd.isna(failed["raw_output"]) and pd.isna(failed["batch_id"])
    skipped = examples.loc["t2:0"]
    assert skipped["generation_status"] == "skipped"
    assert skipped["parse_reason"] == "context_overflow"
    assert skipped["failure_reason"] == "context_overflow"

    blocks = pd.read_parquet(out / "blocks.parquet")
    t11 = blocks[blocks["example_id"] == "t1:1"]
    assert t11["side"].tolist() == ["ref"]
    assert t11["op"].tolist() == ["replace"] and t11["payload"].tolist() == ["b = 3\n"]
    assert t11["start"].tolist() == [1] and t11["end"].tolist() == [2]
    assert t11["payload_len"].tolist() == [6]
    assert t11["matched_index"].isna().all() and t11["q"].isna().all()


def test_censored_em_h2(tmp_path: Path) -> None:
    """An anchor with available_follow_up == 1 has em_h2 censored and null."""
    out = run_scoring(scoring_config(tmp_path, run_inference(make_config(tmp_path))))
    examples = pd.read_parquet(out / "examples.parquet").set_index("example_id")
    row = examples.loc["t1:1"]
    assert row["available_follow_up"] == 1
    assert row["em_h2_status"] == "censored" and pd.isna(row["em_h2"])
    assert row["em_h1"] == 1 and row["em_h1_status"] == "ok"


def test_no_change_baseline_same_ids(tmp_path: Path) -> None:
    """The baseline has one valid row per first-candidate schedule key."""
    run_dir = run_inference(make_config(tmp_path))
    out = run_scoring(scoring_config(tmp_path, run_dir, predictions="no_change", processing_id="base"))
    examples = pd.read_parquet(out / "examples.parquet")
    schedule, _ = read_jsonl(run_dir / "schedule.jsonl")
    assert set(examples["example_id"]) == {s["example_id"] for s in schedule}
    assert (examples["condition_id"] == "no_change").all()
    assert (examples["generation_status"] == "baseline").all()
    assert examples["is_valid"].all()
    assert (examples["predicted_state"] == examples["current_state"]).all()
    assert (examples["context_length_used"] == examples["context_length"]).all()
    # A no-change prediction has no predicted blocks and leaves all the work remaining.
    assert (examples["n_pred_blocks"] == 0).all()
    assert (examples["work_remaining"] == examples["work_needed"]).all()


def test_parquet_dtypes_round_trip(tmp_path: Path) -> None:
    """Nullable dtypes survive the parquet round trip, and no "None" strings appear."""
    out = run_scoring(scoring_config(tmp_path, custom_run(tmp_path)))
    examples = pd.read_parquet(out / "examples.parquet")
    # Lists, not dicts, so the fixed column order is checked too.
    assert [(c, str(t)) for c, t in examples.dtypes.items()] == list(example_columns([1, 2]).items())
    assert {c: str(t) for c, t in pd.read_parquet(out / "blocks.parquet").dtypes.items()} == BLOCK_COLUMNS
    assert str(examples["em_h2"].dtype) == "Int64"
    assert str(examples["batch_id"].dtype) == "Int64"
    assert str(examples["jaccard"].dtype) == "Float64"
    assert str(examples["is_valid"].dtype) == "boolean"
    assert str(examples["hit_max_new_tokens"].dtype) == "boolean"
    assert isinstance(examples["raw_output"].dtype, pd.StringDtype)
    assert not (examples["raw_output"] == "None").any()
    blocks = pd.read_parquet(out / "blocks.parquet")
    assert str(blocks["matched_index"].dtype) == "Int64"
    assert str(blocks["q"].dtype) == "Float64"


def test_output_dir_exists_raises(tmp_path: Path) -> None:
    """Scoring twice with the same processing_id is refused."""
    config = scoring_config(tmp_path, run_inference(make_config(tmp_path)))
    run_scoring(config)
    with pytest.raises(FileExistsError):
        run_scoring(config)


def test_raw_observations_unchanged(tmp_path: Path) -> None:
    """Every observation file has the same sha256 before and after scoring."""
    run_dir = run_inference(make_config(tmp_path))

    def hashes() -> dict[str, str]:
        """Maps each observation file name to its sha256."""
        return {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                for p in sorted((run_dir / "observations").glob("*"))}

    before = hashes()
    out = run_scoring(scoring_config(tmp_path, run_dir))
    assert hashes() == before
    assert (out / "processing_config.yaml").exists()
    provenance = json.loads((out / "provenance.json").read_text(encoding="utf-8"))
    assert {"parser_version", "diff_version", "match_version", "run_fingerprint",
            "dataset_sha", "predictions", "candidate_policy", "git_commit"} <= set(provenance)
    assert provenance["truncated_observation_files"] == []


def test_truncated_tail_recorded_in_provenance(tmp_path: Path) -> None:
    """A partial last line is ignored and its file is named in provenance.json."""
    run_dir = run_inference(make_config(tmp_path))
    with (run_dir / "observations" / "seg000-w00.jsonl").open("ab") as f:
        f.write(b'{"example_id": "t1:0"')  # an interrupted write, no newline
    out = run_scoring(scoring_config(tmp_path, run_dir))
    provenance = json.loads((out / "provenance.json").read_text(encoding="utf-8"))
    assert provenance["truncated_observation_files"] == ["seg000-w00.jsonl"]


def test_unknown_candidate_policy_raises(tmp_path: Path) -> None:
    """Only candidate_policy "first" is accepted."""
    config = scoring_config(tmp_path, run_inference(make_config(tmp_path)), candidate_policy="best")
    with pytest.raises(ValueError, match="candidate_policy"):
        run_scoring(config)


def test_dataset_sha_mismatch_raises(tmp_path: Path) -> None:
    """Scoring against a dataset other than the run's is refused."""
    run_dir = run_inference(make_config(tmp_path))
    other = tmp_path / "other.jsonl"
    other.write_bytes((DATA / "infer_trajs.jsonl").read_bytes() + b"\n")
    with pytest.raises(IntegrityError, match="dataset"):
        run_scoring(scoring_config(tmp_path, run_dir, dataset_path=str(other)))


@pytest.mark.parametrize("raw_output, cut", [
    ("a\n````", "a\n```"),                  # the stopping token "``" overhangs the fence
    ("a\n``` ", "a\n```"),                  # a token "``` " with a trailing space
    ("a\n```python", "a\n```"),             # a token "```python"
    ("```python", "```"),                   # stop matched across the prompt's final "\n"
    ("a\n```\nb\n```", "a\n```"),           # only the first occurrence counts
])
def test_output_before_stop_cuts_after_first_fence(raw_output: str, cut: str) -> None:
    """A stop_string output is cut right after the first "\n" + fence, or after a leading fence."""
    assert output_before_stop(raw_output, "```") == cut


def test_overhanging_stop_parses_as_valid() -> None:
    """Uncut, "a\n````" is unterminated; cut at the real stop, it is the state "a"."""
    assert parse_fenced_v1("a\n````", "```").reason == "unterminated"
    parsed = parse_fenced_v1(output_before_stop("a\n````", "```"), "```")
    assert (parsed.status, parsed.state) == ("valid", "a")


def test_stop_string_row_scored_on_cut_output(tmp_path: Path) -> None:
    """A dummy output "a = 1\nb = 2\n\n````" stops on "\n```" and scores valid; raw_output is stored unchanged."""
    dummy = tmp_path / "dummy.jsonl"
    rows = [
        {"example_id": "t1:0", "candidate_index": 0, "raw_output": "a = 1\nb = 2\n\n````"},
        {"example_id": "t1:1", "candidate_index": 0, "raw_output": "a = 1\nb = 3\n\n```"},
        {"example_id": "t2:0", "candidate_index": 0, "raw_output": "unused\n```"},
    ]
    dummy.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    base = make_config(tmp_path)
    model = dataclasses.replace(base.model, dummy_outputs_path=str(dummy))
    run_dir = run_inference(dataclasses.replace(base, num_candidates=1, model=model))
    out = run_scoring(scoring_config(tmp_path, run_dir))
    row = pd.read_parquet(out / "examples.parquet").set_index("example_id").loc["t1:0"]
    assert row["stop_reason"] == "stop_string"
    assert row["parse_status"] == "valid"
    assert row["predicted_state"] == "a = 1\nb = 2\n"
    assert row["raw_output"] == "a = 1\nb = 2\n\n````"


def test_failed_row_keeps_prompt_fields_of_last_failed_record(tmp_path: Path) -> None:
    """Failed t1:0 (anchor 0, cap 2, no backticks) keeps context_length_used 1 and fence "```"."""
    out = run_scoring(scoring_config(tmp_path, custom_run(tmp_path)))
    row = pd.read_parquet(out / "examples.parquet").set_index("example_id").loc["t1:0"]
    assert row["generation_status"] == "failed"
    assert row["context_length_used"] == 1
    assert row["fence"] == "```"
    assert pd.isna(row["prompt_token_count"])  # a failed generate call returns no token count
    assert pd.isna(row["raw_output"])
