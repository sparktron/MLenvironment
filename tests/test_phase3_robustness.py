"""Exercise the Phase 3 benchmark and its negative controls."""

from copy import deepcopy
from pathlib import Path
from runpy import run_path
from types import SimpleNamespace

import pytest

benchmark = SimpleNamespace(
    **run_path(
        str(Path(__file__).resolve().parents[1] / "scripts/phase3_robustness.py")
    )
)


def test_recovery_ignores_speed_during_the_force_and_requires_full_average() -> None:
    trace = [0.5] * 20 + [5.0] * 6 + [0.0] * 10 + [0.4] * 60

    result = benchmark._recovery(trace, push_index=20, force_steps=6, fell=False)

    assert result == {
        "push_step": 21,
        "pre_push_speed_mps": 0.5,
        "survived_window": True,
        "recovery_steps": 20,
    }


@pytest.mark.parametrize(
    ("fell", "survived"),
    [(True, False), (False, True)],
)
def test_terminal_fall_is_not_alive_at_end_of_recovery_window(fell, survived) -> None:
    trace = [0.5] * (20 + 6 + benchmark.RECOVERY_WINDOW)

    result = benchmark._recovery(trace, push_index=20, force_steps=6, fell=fell)

    assert result["survived_window"] is survived


def test_recovery_distinguishes_missing_push_censoring_and_low_baseline_speed() -> None:
    missed = benchmark._recovery([0.0] * 12, None, 6, fell=True)
    slow = benchmark._recovery([0.1] * 26 + [0.5] * 10, 20, 6, fell=False)
    assert missed["push_step"] is None
    assert missed["survived_window"] is None
    assert slow["push_step"] == 21
    assert slow["survived_window"] is None
    assert slow["recovery_steps"] is None

    summary = benchmark._walker_summary(
        [
            {
                "fell": False,
                "walking_screen_passed": False,
                "forward_displacement_m": 0.0,
                "push": push,
            }
            for push in (missed, slow)
        ],
        1 / 60,
    )["push"]
    assert summary["exposed"] == 1
    assert summary["eligible_for_speed_recovery"] == 0
    assert summary["survival_censored"] == 1
    assert summary["recovered_forward_speed"] == 0
    assert summary["median_recovery_seconds"] is None


def test_walker_screen_rejects_real_zero_and_synchronous_action_rollouts(
    tmp_path,
) -> None:
    cfg = benchmark.to_container(
        benchmark.load_config(
            benchmark.BASELINE_CONFIG, str(benchmark.DEFAULT_CONFIG_DIR)
        )
    )
    cfg["evaluation"] = {"workers": 1}
    cfg["environment"]["terrain"] = deepcopy(benchmark.WALKER_TERRAINS["flat"])
    env = benchmark.diagnostics._evaluation_env(cfg, tmp_path / "absent.zip", 1)
    try:
        for policy in (benchmark._zero_action, benchmark._synchronous_pulse):
            positions = []
            row = benchmark._walker_episode(
                env, policy, benchmark.SEEDS[0], lateral_positions=positions
            )
            assert row["steps"] > 0
            assert len(positions) == row["steps"]
            assert not row["walking_screen_passed"]
    finally:
        env.close()


def test_paired_lateral_offset_uses_relative_positions_and_marks_partial_windows() -> (
    None
):
    offset = benchmark._paired_lateral_offset(
        flat=[4.0, 5.0, 6.0, 7.0],
        pushed=[-2.0, -1.0, -1.5, -4.0],
        push_step=2,
        force_steps=1,
    )
    assert offset == {
        "paired_steps": 2,
        "paired_window_complete": False,
        "peak_lateral_offset_m": 5.0,
    }


def test_arena_controls_exercise_a_real_timeout_and_knockout() -> None:
    result = benchmark._arena_controls()
    assert result["idle"]["outcome"] == "timeout"
    assert result["idle"]["attack_hits"] == 0
    assert result["engage"]["outcome"] == "ko"
    assert result["engage"]["winner"] == "agent_0"
    assert result["engage"]["attack_hits"] > 0
    assert result["engage"]["damage_dealt"] > 0
