"""Run the fixed Phase 3 walker benchmark and scripted arena controls."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections.abc import Callable
from copy import deepcopy
from pathlib import Path
from statistics import mean, median
from typing import Any

import numpy as np
import pybullet as p
from stable_baselines3.common.vec_env import VecEnv

from rl_framework.core.config.config import (
    DEFAULT_CONFIG_DIR,
    load_config,
    to_container,
)
from rl_framework.core.registry import evaluation_env_config, make_env
from rl_framework.core.utils.checkpoint import (
    find_vecnormalize_path_for_model,
    model_zip_path,
)
from rl_framework.physics.locomotion.analysis import walker_diagnostics as diagnostics
from rl_framework.physics.locomotion.config import SimConfig

PROTOCOL_VERSION = 1
SEEDS = tuple(range(31_001, 31_009))
EPISODE_STEPS = 800
BASELINE_CONFIG = "walker_reward_v18_swing_perturbation_continuation"
WALKER_TERRAINS = {
    "flat": {"preset": "flat"},
    "uneven": {"preset": "uneven", "height": 0.035, "wavelength": 0.8},
    "obstacles": {
        "preset": "obstacles",
        "obstacle_height": 0.025,
        "obstacle_height_jitter": 0.15,
        "obstacle_spacing": 1.05,
        "obstacle_spacing_jitter": 0.2,
    },
    "push": {
        "preset": "push_recovery",
        "push_recovery": {
            "force": 180.0,
            "duration_s": 0.1,
            "start_step": 400,
            "interval_steps": 400,
        },
    },
}
FOLLOWUP_TERRAINS = {
    "flat": WALKER_TERRAINS["flat"],
    "obstacles_15mm": {**WALKER_TERRAINS["obstacles"], "obstacle_height": 0.015},
    "obstacles_20mm": {**WALKER_TERRAINS["obstacles"], "obstacle_height": 0.020},
    "obstacles": WALKER_TERRAINS["obstacles"],
    "obstacles_30mm": {**WALKER_TERRAINS["obstacles"], "obstacle_height": 0.030},
    "obstacles_40mm": {**WALKER_TERRAINS["obstacles"], "obstacle_height": 0.040},
    "push": WALKER_TERRAINS["push"],
    "push_strong": {
        **WALKER_TERRAINS["push"],
        "push_recovery": {**WALKER_TERRAINS["push"]["push_recovery"], "force": 450.0},
    },
}
WALKER_PROTOCOLS = {PROTOCOL_VERSION: WALKER_TERRAINS, 2: FOLLOWUP_TERRAINS}
PRE_PUSH_STEPS = 20
RECOVERY_WINDOW = 60
RECOVERY_AVERAGE = 10
RECOVERY_FRACTION = 0.8
MIN_PRE_PUSH_SPEED = 0.2

WalkerPolicy = Callable[[np.ndarray, int], np.ndarray]


def _zero_action(obs: np.ndarray, step: int) -> np.ndarray:
    return np.zeros((1, 10), dtype=np.float32)


def _synchronous_pulse(obs: np.ndarray, step: int) -> np.ndarray:
    action = _zero_action(obs, step)
    direction = 1.0 if (step // 15) % 2 == 0 else -1.0
    action[0, [0, 1, 3, 4]] = direction * np.array([-0.6, 1.0, -0.6, 1.0])
    return action


def _force_steps(terrain: dict[str, Any], sim: SimConfig) -> int:
    """Control steps the push force spans."""
    ticks = max(1, round(terrain["push_recovery"]["duration_s"] / sim.timestep))
    return (ticks + max(1, sim.frame_skip) - 1) // max(1, sim.frame_skip)


def _recovery(
    velocity: list[float], push_index: int | None, force_steps: int, fell: bool
) -> dict[str, Any]:
    """Measure speed recovery after the force ends, using only live samples."""
    if push_index is None:
        return {
            "push_step": None,
            "pre_push_speed_mps": None,
            "survived_window": None,
            "recovery_steps": None,
        }
    before = velocity[max(0, push_index - PRE_PUSH_STEPS) : push_index]
    baseline = mean(before) if len(before) == PRE_PUSH_STEPS else None
    start = push_index + force_steps
    live_end = len(velocity) - int(fell)
    after = velocity[start : min(start + RECOVERY_WINDOW, live_end)]
    recovery_steps = None
    if baseline is not None and baseline >= MIN_PRE_PUSH_SPEED:
        for end in range(RECOVERY_AVERAGE, len(after) + 1):
            if (
                mean(after[end - RECOVERY_AVERAGE : end])
                >= RECOVERY_FRACTION * baseline
            ):
                recovery_steps = end
                break
    survived = len(after) == RECOVERY_WINDOW
    return {
        "push_step": push_index + 1,
        "pre_push_speed_mps": baseline,
        # A time limit before the horizon censors survival. A fall at the
        # horizon counts as a fall, even when a terminal sample was returned.
        "survived_window": survived if survived or fell else None,
        "recovery_steps": recovery_steps,
    }


def _walker_episode(
    env: VecEnv,
    policy: WalkerPolicy,
    seed: int,
    force_steps: int = 0,
    lateral_positions: list[float] | None = None,
) -> dict[str, Any]:
    env.env_method("set_episode_seed_base", seed)
    obs = env.reset()
    if lateral_positions is not None:
        client = env.get_attr("_connection")[0]
        robot = env.get_attr("robot_id")[0]
        position, _ = p.getBasePositionAndOrientation(robot, physicsClientId=client)
        lateral_positions.append(float(position[1]))
    total_reward = 0.0
    peak_z = float("-inf")
    velocity: list[float] = []
    push_index = None
    for step in range(EPISODE_STEPS):
        obs, rewards, dones, infos = env.step(policy(obs, step))
        info = infos[0]
        total_reward += float(rewards[0])
        peak_z = max(peak_z, float(info["z_position"]))
        velocity.append(float(info["lin_vel_x"]))
        if info["push_applied"]:
            if push_index is not None:
                raise RuntimeError("Phase 3 expects one push per episode")
            push_index = step
        if bool(dones[0]):
            break
        if lateral_positions is not None:
            position, _ = p.getBasePositionAndOrientation(robot, physicsClientId=client)
            lateral_positions.append(float(position[1]))
    else:
        raise RuntimeError(
            "Walker did not terminate or truncate within the benchmark limit"
        )

    gait = info["walker_episode"]
    fell = not bool(info.get("TimeLimit.truncated", False))
    displacement = float(gait["forward_displacement"])
    alternating = int(gait["gait_alternating_touchdowns"])
    row = {
        "seed": seed,
        "steps": len(velocity),
        "return": total_reward,
        "fell": fell,
        "termination_reason": info["termination_reason"],
        "forward_displacement_m": displacement,
        "peak_z_m": peak_z,
        "alternating_touchdowns": alternating,
        "walking_screen_passed": not fell
        and displacement >= 3
        and peak_z < 1
        and alternating >= 2,
    }
    if force_steps:
        row["push"] = _recovery(velocity, push_index, force_steps, fell)
    return row


def _paired_lateral_offset(
    flat: list[float], pushed: list[float], push_step: int | None, force_steps: int
) -> dict[str, Any]:
    """Compare same-seed lateral travel from the step before the push."""
    steps = 0
    peak = None
    if push_step is not None:
        start = push_step - 1
        end = min(len(flat) - 1, len(pushed) - 1, start + force_steps + RECOVERY_WINDOW)
        if end > start:
            steps = end - start
            peak = max(
                abs((pushed[i] - pushed[start]) - (flat[i] - flat[start]))
                for i in range(start + 1, end + 1)
            )
    return {
        "paired_steps": steps,
        "paired_window_complete": steps == force_steps + RECOVERY_WINDOW,
        "peak_lateral_offset_m": peak,
    }


def _walker_summary(
    rows: list[dict[str, Any]], control_timestep: float
) -> dict[str, Any]:
    summary = {
        "episodes": len(rows),
        "falls": sum(row["fell"] for row in rows),
        "walking_screen_passes": sum(row["walking_screen_passed"] for row in rows),
        "mean_forward_displacement_m": mean(
            row["forward_displacement_m"] for row in rows
        ),
    }
    if "push" not in rows[0]:
        return summary
    exposed = [row["push"] for row in rows if row["push"]["push_step"] is not None]
    recovered = [
        push["recovery_steps"] for push in exposed if push["recovery_steps"] is not None
    ]
    offsets = [
        push["peak_lateral_offset_m"]
        for push in exposed
        if push.get("paired_window_complete")
    ]
    summary["push"] = {
        "exposed": len(exposed),
        "eligible_for_speed_recovery": sum(
            push["pre_push_speed_mps"] is not None
            and push["pre_push_speed_mps"] >= MIN_PRE_PUSH_SPEED
            for push in exposed
        ),
        "survived_window": sum(push["survived_window"] is True for push in exposed),
        "survival_censored": sum(push["survived_window"] is None for push in exposed),
        "recovered_forward_speed": len(recovered),
        "median_recovery_seconds": median(recovered) * control_timestep
        if recovered
        else None,
        "complete_lateral_pairs": len(offsets),
        "median_peak_lateral_offset_m": median(offsets) if offsets else None,
    }
    return summary


def _arena_controls() -> dict[str, dict[str, Any]]:
    cfg = {
        "type": "organism_arena_parallel",
        "sim": {"spawn_jitter": 0.0},
        "resources": {"food_count": 0},
        "battle_rules": {"max_steps": 100, "attack_falloff": "binary", "damage": 0.25},
    }
    env = make_env("organism_arena_parallel", cfg)
    result = {}
    try:
        for name, actions in (
            ("idle", {agent: np.zeros(3) for agent in env.possible_agents}),
            (
                "engage",
                {"agent_0": np.array([1, 0, 1]), "agent_1": np.array([-1, 0, 0])},
            ),
        ):
            env.reset(seed=SEEDS[0])
            while env.agents:
                _, _, _, _, infos = env.step(actions)
            info = infos["agent_0"]
            result[name] = {
                **info["episode_outcome"],
                "attack_hits": info["episode_metrics"]["attack_hits"],
                "damage_dealt": info["episode_metrics"]["damage_dealt"],
            }
    finally:
        env.close()
    return result


def _checkpoint_hashes(path: Path) -> dict[str, str | None]:
    sidecar = find_vecnormalize_path_for_model(path)
    return {
        "model_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "normalizer_sha256": hashlib.sha256(sidecar.read_bytes()).hexdigest()
        if sidecar
        else None,
    }


def run_benchmark(
    cfg: dict[str, Any],
    checkpoint: Path,
    *,
    protocol: int = PROTOCOL_VERSION,
    seeds: tuple[int, ...] | None = None,
) -> dict[str, Any]:
    """Run one policy alongside the fixed negative and positive controls."""
    seeds = seeds or SEEDS
    if cfg["environment"]["type"] != "walker_bullet":
        raise ValueError("The Phase 3 checkpoint must use walker_bullet")
    terrains = WALKER_PROTOCOLS[protocol]
    cfg = deepcopy(cfg)
    cfg.setdefault("evaluation", {})["workers"] = 1
    termination = cfg["environment"].get("termination") or {}
    cfg["environment"]["termination"] = {**termination, "max_steps": EPISODE_STEPS}
    environment = evaluation_env_config(cfg["environment"], cfg.get("training", {}))
    sim = SimConfig.from_dict(deepcopy(environment.get("sim") or {}))
    path = model_zip_path(checkpoint)
    hashes = _checkpoint_hashes(path)
    model = diagnostics._model_class(cfg).load(str(path), device="cpu")

    def predict(obs: np.ndarray, step: int) -> np.ndarray:
        return np.asarray(model.predict(obs, deterministic=True)[0])

    results = {}
    flat_positions: dict[int, list[float]] = {}
    for scenario, terrain in terrains.items():
        cfg["environment"]["terrain"] = deepcopy(terrain)
        policies = {"checkpoint": predict}
        if scenario == "flat":
            policies.update(
                zero_action=_zero_action, synchronous_pulse=_synchronous_pulse
            )
        force_steps = 0
        if terrain["preset"] == "push_recovery":
            force_steps = _force_steps(terrain, sim)
        env = diagnostics._evaluation_env(cfg, path, 1)
        try:
            results[scenario] = {}
            for name, policy in policies.items():
                rows = []
                for seed in seeds:
                    lateral = (
                        []
                        if name == "checkpoint" and (scenario == "flat" or force_steps)
                        else None
                    )
                    row = _walker_episode(env, policy, seed, force_steps, lateral)
                    if lateral is not None:
                        if scenario == "flat":
                            flat_positions[seed] = lateral
                        else:
                            row["push"].update(
                                _paired_lateral_offset(
                                    flat_positions[seed],
                                    lateral,
                                    row["push"]["push_step"],
                                    force_steps,
                                )
                            )
                    rows.append(row)
                results[scenario][name] = {
                    "summary": _walker_summary(rows, sim.control_timestep),
                    "rows": rows,
                }
        finally:
            env.close()
    if hashes != _checkpoint_hashes(path):
        raise RuntimeError("Checkpoint or normalizer changed during evaluation")
    return {
        "protocol_version": protocol,
        "experiment_name": cfg["experiment_name"],
        "checkpoint": str(path),
        "provenance": hashes,
        "seeds": seeds,
        "episode_steps": EPISODE_STEPS,
        "control_timestep_s": sim.control_timestep,
        "recovery_protocol": {
            "min_pre_push_speed_mps": MIN_PRE_PUSH_SPEED,
            "pre_push_average_steps": PRE_PUSH_STEPS,
            "window_steps": RECOVERY_WINDOW,
            "rolling_average_steps": RECOVERY_AVERAGE,
            "fraction_of_pre_push_speed": RECOVERY_FRACTION,
        },
        "walker_terrains": terrains,
        "walker": results,
        "arena_controls": _arena_controls(),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config-name", default=BASELINE_CONFIG)
    parser.add_argument(
        "--protocol", type=int, choices=WALKER_PROTOCOLS, default=PROTOCOL_VERSION
    )
    parser.add_argument(
        "--first-seed",
        type=int,
        default=SEEDS[0],
        help="first of eight consecutive evaluation seeds",
    )
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    cfg = to_container(load_config(args.config_name, str(DEFAULT_CONFIG_DIR)))
    seeds = tuple(range(args.first_seed, args.first_seed + len(SEEDS)))
    result = run_benchmark(cfg, args.checkpoint, protocol=args.protocol, seeds=seeds)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
