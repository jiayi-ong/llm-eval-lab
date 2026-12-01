"""Trajectory data contract: loading and fail-fast validation (spec section 6)."""
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import yaml

VALID_SPLITS = {"train", "validation", "test"}
MANIFEST_KEYS = ("dataset_name", "dataset_version", "normalization")


class DataContractError(ValueError):
    """Raised when a dataset file violates the data contract."""


@dataclass(frozen=True)
class FileState:
    """One file's full text at one step. Cursor is carried but unused."""

    file_id: str
    content: str
    cursor: object | None


@dataclass(frozen=True)
class Step:
    """One state of the working files in a trajectory."""

    step_index: int
    files: list[FileState]
    metadata: dict


@dataclass(frozen=True)
class Trajectory:
    """An ordered sequence of file states from one editing session."""

    trajectory_id: str
    developer_id: str | None
    work_id: str | None
    split: str
    language: str
    metadata: dict
    steps: list[Step]

    def content(self, i: int) -> str:
        """Returns the text of the single file at step i."""
        return self.steps[i].files[0].content


def _parse_trajectory(record: dict, line_number: int) -> Trajectory:
    """Validates one JSON record and converts it to a Trajectory."""
    where = f"line {line_number}"
    if not isinstance(record, dict):
        raise DataContractError(f"{where}: record is not a JSON object")
    tid = record.get("trajectory_id", "<missing trajectory_id>")
    where = f"trajectory_id={tid!r} ({where})"

    required = ("trajectory_id", "developer_id", "work_id", "split",
                "language", "metadata", "steps")
    for key in required:
        if key not in record:
            raise DataContractError(f"{where}: missing field '{key}'")
    if not isinstance(tid, str):
        raise DataContractError(f"{where}: trajectory_id must be a string")
    if record["split"] not in VALID_SPLITS:
        raise DataContractError(f"{where}: unknown split {record['split']!r}")

    raw_steps = record["steps"]
    if not isinstance(raw_steps, list) or len(raw_steps) < 2:
        raise DataContractError(f"{where}: needs at least 2 steps")

    steps: list[Step] = []
    for position, raw_step in enumerate(raw_steps):
        for key in ("step_index", "files", "metadata"):
            if key not in raw_step:
                raise DataContractError(f"{where}: step {position} missing '{key}'")
        if raw_step["step_index"] != position:
            raise DataContractError(
                f"{where}: step_index {raw_step['step_index']!r} at position "
                f"{position}; indices must run 0..n-1 in order")
        if len(raw_step["files"]) != 1:
            raise DataContractError(
                f"{where}: step {position} has {len(raw_step['files'])} files; "
                "iteration 1 requires exactly one")
        raw_file = raw_step["files"][0]
        for key in ("file_id", "content", "cursor"):
            if key not in raw_file:
                raise DataContractError(f"{where}: step {position} file missing '{key}'")
        if not isinstance(raw_file["content"], str):
            raise DataContractError(f"{where}: step {position} content is not a string")
        file_state = FileState(raw_file["file_id"], raw_file["content"], raw_file["cursor"])
        if steps and file_state.file_id != steps[0].files[0].file_id:
            raise DataContractError(
                f"{where}: file_id {file_state.file_id!r} at step {position} differs "
                f"from {steps[0].files[0].file_id!r} at step 0")
        steps.append(Step(position, [file_state], raw_step["metadata"]))

    return Trajectory(tid, record["developer_id"], record["work_id"], record["split"],
                      record["language"], record["metadata"], steps)


def load_trajectories(path: Path) -> list[Trajectory]:
    """Loads a JSONL file and validates every trajectory.

    Args:
        path: JSONL file, one trajectory per line.

    Returns:
        Trajectories in file order.

    Raises:
        DataContractError: On any violation of spec section 6.2.
    """
    trajectories: list[Trajectory] = []
    seen_ids: set[str] = set()
    with path.open("r", encoding="utf-8") as f:
        for line_number, line in enumerate(f, start=1):
            if not line.strip():
                continue
            trajectory = _parse_trajectory(json.loads(line), line_number)
            if trajectory.trajectory_id in seen_ids:
                raise DataContractError(
                    f"trajectory_id={trajectory.trajectory_id!r}: duplicate id")
            seen_ids.add(trajectory.trajectory_id)
            trajectories.append(trajectory)
    return trajectories


def file_sha256(path: Path) -> str:
    """Returns the hex SHA-256 of the file's raw bytes."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_manifest(path: Path) -> dict:
    """Loads the dataset manifest YAML and checks its required keys."""
    with path.open("r", encoding="utf-8") as f:
        manifest = yaml.safe_load(f)
    if not isinstance(manifest, dict):
        raise DataContractError(f"{path}: manifest is not a mapping")
    for key in MANIFEST_KEYS:
        if key not in manifest:
            raise DataContractError(f"{path}: manifest missing key '{key}'")
    return manifest


def select_split(
    trajectories: list[Trajectory], split: str, split_policy: str
) -> list[Trajectory]:
    """Returns the trajectories of one split, after the split-policy check.

    The developer-disjointness check runs over all loaded trajectories, not
    only the selected split, because overlap with any other split is the risk.

    Args:
        trajectories: All loaded trajectories.
        split: Split to keep.
        split_policy: "developer_disjoint" or "none".

    Raises:
        DataContractError: If the policy is unknown or a developer spans splits.
    """
    if split_policy not in ("developer_disjoint", "none"):
        raise DataContractError(f"unknown split_policy {split_policy!r}")
    if split_policy == "developer_disjoint":
        splits_by_developer: dict[str, set[str]] = {}
        for t in trajectories:
            if t.developer_id is not None:  # null developers cannot be checked
                splits_by_developer.setdefault(t.developer_id, set()).add(t.split)
        for developer, splits in splits_by_developer.items():
            if len(splits) > 1:
                raise DataContractError(
                    f"developer_id={developer!r} appears in splits {sorted(splits)}")
    return [t for t in trajectories if t.split == split]
