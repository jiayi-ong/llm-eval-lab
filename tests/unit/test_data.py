"""Tests for the trajectory data contract."""
import copy
import json
from pathlib import Path

import pytest

from nep_eval.data import (
    DataContractError,
    file_sha256,
    load_manifest,
    load_trajectories,
    select_split,
)


def make_record(
    trajectory_id: str = "t1",
    developer_id: str | None = "d1",
    split: str = "test",
) -> dict:
    """Builds a valid two-step trajectory record."""
    return {
        "trajectory_id": trajectory_id,
        "developer_id": developer_id,
        "work_id": None,
        "split": split,
        "language": "python",
        "metadata": {},
        "steps": [
            {"step_index": i, "metadata": {},
             "files": [{"file_id": "a.py", "content": f"x = {i}\n", "cursor": None}]}
            for i in range(2)
        ],
    }


def write_jsonl(path: Path, records: list[dict]) -> Path:
    """Writes records to a JSONL file and returns its path."""
    with path.open("w", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
    return path


def test_valid_file_loads(tmp_path: Path) -> None:
    """A valid file loads into typed objects."""
    path = write_jsonl(tmp_path / "d.jsonl", [make_record()])
    trajectories = load_trajectories(path)
    assert trajectories[0].trajectory_id == "t1"
    assert trajectories[0].content(1) == "x = 1\n"
    assert trajectories[0].steps[0].files[0].file_id == "a.py"


def test_duplicate_trajectory_id_raises(tmp_path: Path) -> None:
    """Two records with the same id are rejected."""
    path = write_jsonl(tmp_path / "d.jsonl", [make_record("dup"), make_record("dup")])
    with pytest.raises(DataContractError, match="dup"):
        load_trajectories(path)


def test_missing_field_raises(tmp_path: Path) -> None:
    """A record without 'language' is rejected."""
    record = make_record("t9")
    del record["language"]
    path = write_jsonl(tmp_path / "d.jsonl", [record])
    with pytest.raises(DataContractError, match="t9"):
        load_trajectories(path)


def test_step_index_not_contiguous_raises(tmp_path: Path) -> None:
    """Step indices [0, 2] are rejected."""
    record = make_record("t9")
    record["steps"][1]["step_index"] = 2
    path = write_jsonl(tmp_path / "d.jsonl", [record])
    with pytest.raises(DataContractError, match="t9"):
        load_trajectories(path)


def test_fewer_than_two_steps_raises(tmp_path: Path) -> None:
    """A one-step trajectory is rejected."""
    record = make_record("t9")
    record["steps"] = record["steps"][:1]
    path = write_jsonl(tmp_path / "d.jsonl", [record])
    with pytest.raises(DataContractError, match="t9"):
        load_trajectories(path)


def test_multiple_files_per_step_raises(tmp_path: Path) -> None:
    """Two files in one step are rejected in iteration 1."""
    record = make_record("t9")
    record["steps"][0]["files"].append(copy.deepcopy(record["steps"][0]["files"][0]))
    path = write_jsonl(tmp_path / "d.jsonl", [record])
    with pytest.raises(DataContractError, match="t9"):
        load_trajectories(path)


def test_inconsistent_file_id_raises(tmp_path: Path) -> None:
    """A file_id that changes between steps is rejected."""
    record = make_record("t9")
    record["steps"][1]["files"][0]["file_id"] = "b.py"
    path = write_jsonl(tmp_path / "d.jsonl", [record])
    with pytest.raises(DataContractError, match="t9"):
        load_trajectories(path)


def test_non_string_content_raises(tmp_path: Path) -> None:
    """Non-string content is rejected."""
    record = make_record("t9")
    record["steps"][0]["files"][0]["content"] = 5
    path = write_jsonl(tmp_path / "d.jsonl", [record])
    with pytest.raises(DataContractError, match="t9"):
        load_trajectories(path)


def test_unknown_split_raises(tmp_path: Path) -> None:
    """A split outside train/validation/test is rejected."""
    path = write_jsonl(tmp_path / "d.jsonl", [make_record("t9", split="dev")])
    with pytest.raises(DataContractError, match="t9"):
        load_trajectories(path)


def test_developer_disjoint_violation_raises(tmp_path: Path) -> None:
    """One developer in train and test violates developer_disjoint."""
    path = write_jsonl(tmp_path / "d.jsonl", [
        make_record("t1", "d1", "train"), make_record("t2", "d1", "test")])
    trajectories = load_trajectories(path)
    with pytest.raises(DataContractError, match="d1"):
        select_split(trajectories, "test", "developer_disjoint")


def test_split_policy_none_allows_overlap(tmp_path: Path) -> None:
    """With policy 'none' the overlap is allowed and the split is filtered."""
    path = write_jsonl(tmp_path / "d.jsonl", [
        make_record("t1", "d1", "train"), make_record("t2", "d1", "test")])
    selected = select_split(load_trajectories(path), "test", "none")
    assert [t.trajectory_id for t in selected] == ["t2"]


def test_non_ascii_round_trip(tmp_path: Path) -> None:
    """Non-ASCII content loads back identical."""
    record = make_record()
    record["steps"][0]["files"][0]["content"] = "x = 'ä→'\n"
    path = write_jsonl(tmp_path / "d.jsonl", [record])
    assert load_trajectories(path)[0].content(0) == "x = 'ä→'\n"


def test_manifest_requires_keys(tmp_path: Path) -> None:
    """A manifest missing 'normalization' is rejected; a full one loads."""
    bad = tmp_path / "bad.yaml"
    bad.write_text("dataset_name: x\ndataset_version: '1'\n", encoding="utf-8")
    with pytest.raises(DataContractError, match="normalization"):
        load_manifest(bad)
    good = tmp_path / "good.yaml"
    good.write_text("dataset_name: x\ndataset_version: '1'\nnormalization: none\n",
                    encoding="utf-8")
    assert load_manifest(good)["dataset_name"] == "x"


def test_file_sha256_known_value(tmp_path: Path) -> None:
    """SHA-256 of b'abc' matches the published test vector."""
    path = tmp_path / "f.bin"
    path.write_bytes(b"abc")
    assert file_sha256(path) == (
        "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad")
