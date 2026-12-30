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


def test_followup_changes_only_obstacle_height_and_push_force() -> None:
    original, followup = (benchmark.WALKER_PROTOCOLS[i] for i in (1, 2))
    assert {name: followup[name] for name in ("flat", "push", "obstacles")} == {
        name: original[name] for name in ("flat", "push", "obstacles")
    }
    obstacle_specs = [
        spec for spec in followup.values() if spec["preset"] == "obstacles"
    ]
    assert [spec["obstacle_height"] for spec in obstacle_specs] == [
        0.015,
        0.020,
        0.025,
        0.030,
        0.040,
    ]
    for spec in obstacle_specs:
        assert {**spec, "obstacle_height": 0.025} == original["obstacles"]
    push = followup["push_strong"]["push_recovery"]
    assert push["force"] == 450
    assert {**push, "force": 180.0} == original["push"]["push_recovery"]


def test_followup_scores_both_pushes_against_same_seed_flat(
    tmp_path, monkeypatch
) -> None:
    checkpoint = tmp_path / "model.zip"
    checkpoint.write_bytes(b"checkpoint")
    globals_ = benchmark.run_benchmark.__globals__
    monkeypatch.setitem(globals_, "SEEDS", (31001,))
    monkeypatch.setitem(globals_, "_arena_controls", dict)
    monkeypatch.setattr(
        benchmark.diagnostics,
        "_model_class",
        lambda cfg: SimpleNamespace(load=lambda *args, **kwargs: object()),
    )
    monkeypatch.setattr(
        benchmark.diagnostics,
        "_evaluation_env",
        lambda cfg, *args: SimpleNamespace(
            terrain=deepcopy(cfg["environment"]["terrain"]), close=lambda: None
        ),
    )

    def episode(env, policy, seed, force_steps, lateral):
        row = {
            "fell": False,
            "walking_screen_passed": True,
            "forward_displacement_m": 4,
        }
        if env.terrain["preset"] == "push_recovery":
            assert force_steps == 6
            lateral.extend(
                [0] * 401 + [env.terrain["push_recovery"]["force"] / 1000] * 66
            )
            row["push"] = benchmark._recovery([1.0] * 500, 400, force_steps, fell=False)
        elif lateral is not None:
            lateral.extend([0] * 467)
        return row

    monkeypatch.setitem(globals_, "_walker_episode", episode)
    cfg = {"environment": {"type": "walker_bullet"}, "experiment_name": "test"}
    result = benchmark.run_benchmark(cfg, checkpoint, protocol=2, seeds=(32001,))
    assert result["protocol_version"] == 2
    assert result["seeds"] == (32001,)
    for name, offset in (("push", 0.18), ("push_strong", 0.45)):
        push = result["walker"][name]["checkpoint"]["summary"]["push"]
        assert push["exposed"] == push["complete_lateral_pairs"] == 1
        assert push["median_peak_lateral_offset_m"] == offset
