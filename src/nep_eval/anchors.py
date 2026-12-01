"""Anchor scheduling and visible context (one anchor per step except the last)."""
from dataclasses import dataclass

from nep_eval.data import Step, Trajectory

HORIZON = 1  # Iteration 1 predicts only the next state.


@dataclass(frozen=True)
class ScheduledItem:
    """One (example, candidate) generation request."""

    example_id: str
    candidate_index: int
    trajectory_id: str
    developer_id: str | None
    language: str
    anchor_index: int
    requested_context_cap: int
    context_length: int  # Actual number of visible steps, at most the cap.
    horizon: int
    available_follow_up: int  # Number of steps after the anchor.


def make_example_id(trajectory_id: str, anchor_index: int) -> str:
    """Returns the example ID for an anchor of a trajectory."""
    return f"{trajectory_id}:{anchor_index}"


def build_schedule(
    trajectories: list[Trajectory], context_cap: int, num_candidates: int
) -> list[ScheduledItem]:
    """Lists every (anchor, candidate) pair.

    Every step except the last is an anchor, so the anchor set does not depend
    on the context cap. Only the visible context length does.

    Args:
        trajectories: Trajectories in file order.
        context_cap: Maximum number of visible steps, anchor included.
        num_candidates: Candidates generated per example.

    Returns:
        Items ordered by trajectory, then anchor, then candidate.
    """
    items: list[ScheduledItem] = []
    for trajectory in trajectories:
        num_steps = len(trajectory.steps)
        for anchor in range(num_steps - 1):
            for candidate in range(num_candidates):
                items.append(ScheduledItem(
                    example_id=make_example_id(trajectory.trajectory_id, anchor),
                    candidate_index=candidate,
                    trajectory_id=trajectory.trajectory_id,
                    developer_id=trajectory.developer_id,
                    language=trajectory.language,
                    anchor_index=anchor,
                    requested_context_cap=context_cap,
                    context_length=min(anchor + 1, context_cap),
                    horizon=HORIZON,
                    available_follow_up=num_steps - 1 - anchor,
                ))
    return items


def visible_steps(trajectory: Trajectory, anchor_index: int, context_cap: int) -> list[Step]:
    """Returns the steps the model may see: max(0, a-c+1) through a inclusive.

    No step after the anchor is ever included, so the target cannot leak.
    """
    start = max(0, anchor_index - context_cap + 1)
    return trajectory.steps[start:anchor_index + 1]
