"""Work accounting: which scheduled keys still need an attempt, and sharding (spec 7.6)."""

from nep_eval.anchors import ScheduledItem
from nep_eval.store import IntegrityError

Key = tuple[str, int]


WorkItem = tuple[str, int, int]  # (example_id, candidate_index, attempt_index)


def remaining_work(
    schedule: list[ScheduledItem], records: list[dict], max_attempts: int
) -> list[WorkItem]:
    """Lists the scheduled keys that still need a generation attempt (spec 7.6 step 3).

    A key is finished when it has a completed or skipped record, or when it has
    max_attempts failed records. The next attempt index of an open key is its
    number of failed records.

    Args:
        schedule: The full schedule.
        records: All observation records of the run.
        max_attempts: Maximum number of attempts per key.

    Returns:
        (example_id, candidate_index, next_attempt_index) in schedule order.

    Raises:
        IntegrityError: On a record whose key is not scheduled, an unknown
            status, or two completed records for one key.
    """
    counts: dict[Key, dict[str, int]] = {
        (s.example_id, s.candidate_index): {"completed": 0, "failed": 0, "skipped": 0} for s in schedule
    }
    for record in records:
        key = (record["example_id"], record["candidate_index"])
        if key not in counts:
            raise IntegrityError(f"observation for unscheduled key {key}")
        if record["status"] not in counts[key]:
            raise IntegrityError(f"unknown status {record['status']!r} for key {key}")
        counts[key][record["status"]] += 1
        if counts[key]["completed"] > 1:
            raise IntegrityError(f"two completed records for key {key}")

    work: list[WorkItem] = []
    for key, c in counts.items():  # dicts keep insertion order, which is schedule order
        if c["completed"] == 0 and c["skipped"] == 0 and c["failed"] < max_attempts:
            work.append((key[0], key[1], c["failed"]))
    return work


def shard(items: list, n_workers: int) -> list[list]:
    """Splits items round-robin: item i goes to shard i mod n_workers."""
    return [items[w::n_workers] for w in range(n_workers)]
