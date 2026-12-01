"""Tests for anchor scheduling and visible context."""
from nep_eval.anchors import build_schedule, visible_steps
from nep_eval.data import FileState, Step, Trajectory


def make_trajectory(trajectory_id: str, num_steps: int) -> Trajectory:
    """Builds a single-file trajectory with distinct content per step."""
    steps = [
        Step(i, [FileState("f.py", f"v{i}\n", None)], {})
        for i in range(num_steps)
    ]
    return Trajectory(trajectory_id, "dev", None, "test", "python", {}, steps)


def test_ten_states_cap_five() -> None:
    """A 10-step trajectory yields 9 anchors with a growing then capped context."""
    schedule = build_schedule([make_trajectory("t", 10)], 5, 1)
    assert [s.context_length for s in schedule] == [1, 2, 3, 4, 5, 5, 5, 5, 5]
    assert [s.available_follow_up for s in schedule] == [9, 8, 7, 6, 5, 4, 3, 2, 1]
    assert all(s.horizon == 1 for s in schedule)


def test_two_state_trajectory_single_anchor() -> None:
    """A 2-step trajectory has exactly one anchor."""
    schedule = build_schedule([make_trajectory("t", 2)], 5, 1)
    assert len(schedule) == 1
    assert schedule[0].context_length == 1
    assert schedule[0].available_follow_up == 1


def test_anchor_set_independent_of_cap() -> None:
    """Changing the context cap must not change which examples exist."""
    trajectories = [make_trajectory("a", 6), make_trajectory("b", 3)]
    ids = [
        [s.example_id for s in build_schedule(trajectories, cap, 1)]
        for cap in (1, 3, 5)
    ]
    assert ids[0] == ids[1] == ids[2]


def test_candidates_expand_schedule() -> None:
    """Two candidates double the items, with indices 0 and 1 per example."""
    schedule = build_schedule([make_trajectory("t", 4)], 3, 2)
    assert len(schedule) == 6
    assert [s.candidate_index for s in schedule] == [0, 1] * 3
    assert [s.example_id for s in schedule[::2]] == ["t:0", "t:1", "t:2"]


def test_visible_steps_never_include_future() -> None:
    """The last visible step is always the anchor itself."""
    trajectory = make_trajectory("t", 8)
    for a in range(7):
        steps = visible_steps(trajectory, a, 3)
        assert max(s.step_index for s in steps) == a
        assert len(steps) == min(a + 1, 3)
