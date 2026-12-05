"""Run the registered v14 checkpoint comparison for one seed pair."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from stable_baselines3.common.utils import set_random_seed
from walker_forced_lift import run_dose, summarise

from rl_framework.core.config.config import (
    DEFAULT_CONFIG_DIR,
    load_config,
    to_container,
)
from rl_framework.physics.locomotion.analysis import walker_diagnostics as wd

CONFIGS = {
    "v9": "walker_reward_v9_flight_cost",
    "v14": "walker_reward_v14_push_continuation",
    # Not part of the registered comparison; evaluated on the same conditions
    # for the 2026-11-27 ramp-end rescore (from-scratch retrains).
    "v10": "walker_reward_v10_stance_duty",
    "lowvel": "walker_low_velocity_candidate",
    # The 2026-11-29 cadence-shaping continuation, compared against frozen v14.
    "v16": "walker_reward_v16_cadence_continuation",
    # The 2026-11-30 attribution control: v14 continued 5M steps, config unchanged.
    "v14ctl": "walker_reward_v14_push_control_continuation",
    # The 2026-12-01 terrain-robust cadence continuation: v16 plus uneven terrain.
    "v17": "walker_reward_v17_terrain_cadence_continuation",
    # The 2026-12-02 swing-perturbation continuation: v17 plus forced-lift pulses.
    "v18": "walker_reward_v18_swing_perturbation_continuation",
    # The 2026-12-05 obstacle continuation: v18 plus 2.5 cm obstacles.
    "v19": "walker_reward_v19_obstacle_continuation",
}
REGISTERED_POLICIES = ("v9", "v14")


def push_terrain(force, interval, start):
    return {
        "preset": "push_recovery",
        "push_recovery": {
            "force": force,
            "interval_steps": interval,
            "start_step": start,
            "duration_s": 0.1,
        },
    }


TERRAINS = {
    "flat": {"preset": "flat"},
    "uneven": {"preset": "uneven", "height": 0.025},
    "obstacles_2cm": {"preset": "obstacles", "obstacle_height": 0.02},
    "obstacles_3cm": {"preset": "obstacles", "obstacle_height": 0.03},
    "obstacles_10cm": {"preset": "obstacles", "obstacle_height": 0.10},
    "push_180": push_terrain(180.0, 120, 60),
    "push_strong": push_terrain(240.0, 120, 60),
    "push_timing": push_terrain(180.0, 90, 90),
}


def transfer_rows(env, model, seed, episodes, terrain):
    env.env_method("set_episode_seed_base", seed)
    obs = env.reset()
    rows = []
    steps, total_reward, first_x, pushes = 0, 0.0, None, []
    while len(rows) < episodes:
        action, _ = model.predict(obs, deterministic=False)
        obs, rewards, done, infos = env.step(action)
        steps += 1
        total_reward += float(rewards[0])
        info = infos[0]
        x = float(info["x_position"])
        if first_x is None:
            first_x = x
        if info.get("push_applied", False):
            pushes.append(steps)
        if not done[0]:
            continue
        spec = terrain.get("push_recovery")
        expected = (
            list(range(spec["interval_steps"] + 1, steps + 1, spec["interval_steps"]))
            if spec
            else []
        )
        if pushes != expected:
            raise RuntimeError(f"Unexpected pushes: {pushes}; expected {expected}")
        rows.append(
            {
                "episode_seed": seed + len(rows),
                "steps": steps,
                "return": total_reward,
                "fell": info["termination_reason"] != "time_limit",
                "forward_displacement": x - first_x,
                "push_steps": pushes,
            }
        )
        steps, total_reward, first_x, pushes = 0, 0.0, None, []
    return rows


def transfer_summary(rows):
    falls = sum(row["fell"] for row in rows)
    lags = [row["steps"] - step for row in rows for step in row["push_steps"]]
    return {
        "falls": falls,
        "fall_ci95": list(wd.wilson_interval(falls, len(rows))),
        **{
            key: float(np.mean([row[key] for row in rows]))
            for key in ("steps", "return", "forward_displacement")
        },
        "push_count": len(lags),
        "push_survival_counts": {
            str(window): sum(lag >= window for lag in lags) for window in (30, 60, 120)
        },
    }


def evaluate(config_name, seed, episodes, episode_base=None):
    """Evaluate ``seed``'s checkpoint on episodes ``first..first+episodes-1``.

    ``episode_base`` defaults to the training seed, which reproduces every
    registered run before the 2026-11-30 adoption test.
    """
    first = seed if episode_base is None else episode_base
    cfg = to_container(load_config(config_name, str(DEFAULT_CONFIG_DIR)))
    cfg["seed"] = cfg["environment"]["seed"] = seed
    cfg.setdefault("evaluation", {})["workers"] = 1
    path = Path("outputs") / config_name / f"seed_{seed}/checkpoints/final_model.zip"
    model = wd._model_class(cfg).load(str(path), device="cpu")
    result = {
        "config": config_name,
        "checkpoint_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "normalizer_sha256": hashlib.sha256(
            path.with_name("final_model_vecnormalize.pkl").read_bytes()
        ).hexdigest(),
        "transfer": {},
        "forced_lift": {},
    }
    for name, terrain in TERRAINS.items():
        cfg["environment"]["terrain"] = terrain
        set_random_seed(first, using_cuda=False)
        env = wd._evaluation_env(cfg, path, 1)
        try:
            rows = transfer_rows(env, model, first, episodes, terrain)
        finally:
            env.close()
        result["transfer"][name] = {"rows": rows, "summary": transfer_summary(rows)}
        print(config_name, seed, name, "done", flush=True)
    cfg["environment"]["terrain"] = TERRAINS["flat"]
    env = wd._evaluation_env(cfg, path, 1)
    try:
        base = None
        for dose in (0.0, 0.4):
            set_random_seed(first, using_cuda=False)
            rows = run_dose(model, env, first, episodes, dose, pulse_steps=8)
            base = rows if base is None else base
            result["forced_lift"][str(dose)] = {
                "rows": rows,
                "summary": summarise(rows, base),
            }
    finally:
        env.close()
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", required=True, type=int, choices=range(21, 26))
    parser.add_argument("--episodes", type=int, default=100)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument(
        "--policies",
        default=",".join(REGISTERED_POLICIES),
        help="Comma-separated policies to run (default: the registered v9,v14).",
    )
    parser.add_argument(
        "--episode-seed-base",
        type=int,
        help="First episode seed (default: the training seed, as in every "
        "registered run before the 2026-11-30 adoption test).",
    )
    args = parser.parse_args()
    if args.episodes < 1:
        parser.error("--episodes must be positive")
    policies = [key.strip() for key in args.policies.split(",") if key.strip()]
    unknown = sorted(set(policies) - set(CONFIGS))
    if unknown or not policies:
        parser.error(f"--policies must name some of {sorted(CONFIGS)}; got {unknown}")
    result = {
        "seed": args.seed,
        "episodes_per_condition": args.episodes,
        "episode_seed_base": (
            args.seed if args.episode_seed_base is None else args.episode_seed_base
        ),
        "terrains": TERRAINS,
        "policies": {
            key: evaluate(
                CONFIGS[key], args.seed, args.episodes, args.episode_seed_base
            )
            for key in policies
        },
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
