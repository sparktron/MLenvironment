"""Collect and score v14 Step 0 using the production repeated-push schedule."""

import argparse
import hashlib
import json
import math
import platform
import subprocess
from importlib.metadata import version
from pathlib import Path

import gymnasium as gym
import numpy as np
import pybullet as p
from stable_baselines3.common.utils import set_random_seed

from rl_framework.core.config.config import DEFAULT_CONFIG_DIR, load_config, to_container
from rl_framework.physics.locomotion.analysis import walker_diagnostics as wd

SEEDS = range(21, 26)
PUSH_STEPS = tuple(range(121, 722, 120))
TERRAIN = {
    "preset": "push_recovery",
    "push_recovery": {"interval_steps": 120, "start_step": 60, "force": 180.0},
}


class PushTrace(gym.Wrapper):
    def orientation(self):
        base = self.unwrapped
        _, quat = p.getBasePositionAndOrientation(
            base.robot_id, physicsClientId=base._connection
        )
        roll, _, yaw = p.getEulerFromQuaternion(quat)
        return roll, yaw, p.getMatrixFromQuaternion(quat)[5]

    def reset(self, **kwargs):
        result = self.env.reset(**kwargs)
        _, self.reset_yaw, _ = self.orientation()
        self.pushes = []
        return result

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        base = self.unwrapped
        step = base.step_count
        if info["push_applied"]:
            self.pushes.append([step, int(np.sign(base._pushes.vector[1]))])
        if terminated or truncated:
            roll, yaw, torso_up_y = self.orientation()
            info["push_trace"] = {
                "end_step": step,
                "fell": bool(terminated),
                "reason": info["termination_reason"],
                "roll_rad": roll,
                "torso_up_world_y": torso_up_y,
                "yaw_change_rad": math.remainder(yaw - self.reset_yaw, math.tau),
                "pushes": self.pushes,
            }
        return obs, reward, terminated, truncated, info


def collect(seed, episodes):
    cfg = to_container(load_config("walker_reward_v9_flight_cost", str(DEFAULT_CONFIG_DIR)))
    cfg["seed"] = cfg["environment"]["seed"] = seed
    cfg["environment"]["terrain"] = TERRAIN
    # A local worker provides direct terminal access and uses the same set
    # of environment seeds as the transfer suite's strided workers.
    cfg.setdefault("evaluation", {})["workers"] = 1
    path = Path("outputs") / cfg["experiment_name"] / f"seed_{seed}/checkpoints/final_model.zip"
    set_random_seed(seed, using_cuda=False)
    model = wd._model_class(cfg).load(str(path), device="cpu")
    env = wd._evaluation_env(cfg, path, episodes)
    vec = env
    while hasattr(vec, "venv"):
        vec = vec.venv
    vec.envs[0] = PushTrace(vec.envs[0])
    rows = []
    try:
        env.env_method("set_episode_seed_base", seed)
        obs = env.reset()
        while len(rows) < episodes:
            action, _ = model.predict(obs, deterministic=False)
            obs, _, done, infos = env.step(action)
            if not done[0]:
                continue
            row = infos[0]["push_trace"]
            expected = [step for step in PUSH_STEPS if step <= row["end_step"]]
            if [step for step, _ in row["pushes"]] != expected:
                raise RuntimeError(f"Unexpected push schedule: {row}")
            row["episode_seed"] = seed + len(rows)
            roll_sign = int(np.sign(row["roll_rad"]))
            row["roll_sign"] = roll_sign
            if row["fell"] and row["pushes"]:
                push_step, direction = row["pushes"][-1]
                row["lag_steps"] = row["end_step"] - push_step
                row["last_push_y_sign"] = direction
                # Positive roll tilts the torso's up axis toward body -y.
                row["toward_last_push"] = -roll_sign == direction
                row["world_toward_last_push"] = row["torso_up_world_y"] * direction > 0
            rows.append(row)
    finally:
        env.close()
    return {
        "config": cfg,
        "checkpoint_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "rows": rows,
    }


def score(seeds):
    def counts(rows):
        falls = [r for r in rows if r["fell"]]
        cycle = [r for r in falls if 121 <= r["end_step"] <= 720]
        pushed = [r for r in falls if r["pushes"]]
        return {
            "episodes": len(rows),
            "falls": len(falls),
            "before_first": sum(r["end_step"] < 121 for r in falls),
            "after_720": sum(r["end_step"] > 720 for r in falls),
            "cycle_falls": len(cycle),
            "lag_at_most_60": sum(r["lag_steps"] <= 60 for r in cycle),
            "post_push_falls": len(pushed),
            "toward_push": sum(r["toward_last_push"] for r in pushed),
            "cycle_toward_push": sum(r["toward_last_push"] for r in cycle),
        }

    pooled = [r for seed in seeds.values() for r in seed["rows"]]
    rng = np.random.default_rng(0)
    intervals = {}
    for name, eligible, hit in (
        ("lag", lambda r: r["fell"] and 121 <= r["end_step"] <= 720,
         lambda r: r["lag_steps"] <= 60),
        ("direction", lambda r: r["fell"] and bool(r["pushes"]),
         lambda r: r["toward_last_push"]),
        ("cycle_direction", lambda r: r["fell"] and 121 <= r["end_step"] <= 720,
         lambda r: r["toward_last_push"]),
        ("world_direction", lambda r: r["fell"] and bool(r["pushes"]),
         lambda r: r["world_toward_last_push"]),
    ):
        sample = np.array([int(hit(r)) if eligible(r) else -1 for r in pooled])
        if not np.any(sample >= 0):
            intervals[name] = None
            continue
        draws = rng.choice(sample, (10_000, len(sample)))
        denom = (draws >= 0).sum(axis=1)
        ratios = (draws == 1).sum(axis=1)[denom > 0] / denom[denom > 0]
        intervals[name] = [float(sample[sample >= 0].mean()),
                           *np.quantile(ratios, [0.025, 0.975]).tolist()]
    acute = intervals["lag"] is not None and intervals["lag"][1] > 0.5
    directed = intervals["direction"] is not None and intervals["direction"][1] > 0.5
    return {
        "per_seed": {seed: counts(data["rows"]) for seed, data in seeds.items()},
        "pooled": counts(pooled),
        "intervals": intervals,
        "classification": ("acute" if directed else "acute, undirected")
        if acute else "delayed/cumulative",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, choices=SEEDS)
    parser.add_argument("--episodes", type=int, default=100)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if args.seed is not None:
        metadata = {
            "commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
            "git_status": subprocess.check_output(["git", "status", "--porcelain"], text=True),
            "python": platform.python_version(),
            "versions": {name: version(name) for name in ("numpy", "torch", "stable-baselines3", "pybullet")},
        }
        result = {**metadata, **collect(args.seed, args.episodes)}
        (args.out / f"seed_{args.seed}.json").write_text(json.dumps(result, indent=2) + "\n")
    else:
        seeds = {s: json.loads((args.out / f"seed_{s}.json").read_text()) for s in SEEDS}
        for seed, data in seeds.items():
            if [r["episode_seed"] for r in data["rows"]] != list(range(seed, seed + args.episodes)):
                raise ValueError(f"Unexpected episode seeds for policy {seed}")
        summary = json.dumps(score(seeds), indent=2)
        (args.out / "summary.json").write_text(summary + "\n")
        print(summary)


if __name__ == "__main__":
    main()
