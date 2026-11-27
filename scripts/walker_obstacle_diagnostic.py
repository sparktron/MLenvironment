"""Replay matched flat, 2 cm, and 3 cm first-obstacle approaches on v14."""

import argparse
import gzip
import hashlib
import json
from pathlib import Path
from unittest.mock import patch

import gymnasium as gym
import numpy as np
import pybullet as p
from stable_baselines3.common.utils import set_random_seed

from rl_framework.core.config.config import (
    DEFAULT_CONFIG_DIR,
    load_config,
    to_container,
)
from rl_framework.physics.locomotion.analysis import walker_diagnostics as wd
from rl_framework.physics.locomotion.robot import FOOT_H, FOOT_LINKS

CONFIG = "walker_reward_v14_push_continuation"
HEIGHTS = {"flat": 0.0, "2cm": 0.02, "3cm": 0.03}
NEAR_X, FAR_X = 1.10, 1.30
RECOVERY_STEPS = 60
SHIN_LINKS = (1, 4)
TRACE_COLUMNS = (
    "step",
    "torso_x",
    "torso_z",
    "vx",
    "roll",
    "pitch",
    "right_x_min",
    "right_x_max",
    "right_z_min",
    "right_foot_contact",
    "left_x_min",
    "left_x_max",
    "left_z_min",
    "left_foot_contact",
)


def contact_kind(contact, base):
    link = contact[3]
    if link in SHIN_LINKS:
        return "shin"
    if link not in FOOT_LINKS:
        return "other"
    if contact[7][0] < -0.5:
        state = p.getLinkState(base.robot_id, link, physicsClientId=base._connection)
        rotation = p.getMatrixFromQuaternion(state[5])
        local_x = sum(
            (a - b) * r for a, b, r in zip(contact[5], state[4], rotation[::3])
        )
        return "toe_entry" if local_x >= 0.5 * FOOT_H[0] else "foot_entry"
    return "foot_top" if contact[7][2] > 0.5 else "foot_other"


class ObstacleTrace(gym.Wrapper):
    def __init__(self, env, body):
        super().__init__(env)
        self.base = env.unwrapped
        self.body = body
        self.contacts = {}
        self.first_manifold_step = None
        self.ticks = 0
        self.approach = None
        self.foot_passages = [None, None]
        self.crossed = None
        self.trace = []
        self.prefix_hashes = []
        self.max_x = 0.0

    def sample_tick(self):
        self.ticks += 1
        for contact in p.getContactPoints(
            self.base.robot_id, self.body, physicsClientId=self.base._connection
        ):
            step = self.base.step_count + 1
            if self.first_manifold_step is None:
                self.first_manifold_step = step
            force = float(contact[9])
            if force <= 0.0:
                continue
            kind = contact_kind(contact, self.base)
            key = f"{contact[3]}:{kind}"
            if key not in self.contacts:
                self.contacts[key] = {
                    "link": contact[3],
                    "kind": kind,
                    "first_step": step,
                    "first_tick": self.ticks,
                    "peak_force_n": force,
                }
            else:
                self.contacts[key]["peak_force_n"] = max(
                    force, self.contacts[key]["peak_force_n"]
                )

    def step(self, action):
        physics_step = p.stepSimulation

        def sample_step(*args, **kwargs):
            physics_step(*args, **kwargs)
            self.sample_tick()

        if self.body is None:
            obs, reward, terminated, truncated, info = self.env.step(action)
        else:
            with patch.object(p, "stepSimulation", sample_step):
                obs, reward, terminated, truncated, info = self.env.step(action)

        step, x = self.base.step_count, float(info["x_position"])
        self.max_x = max(self.max_x, x)
        if self.first_manifold_step is None:
            state = np.asarray(
                [x, info["z_position"], info["lin_vel_x"]], dtype=np.float64
            )
            digest = hashlib.sha256(obs.tobytes() + action.tobytes() + state.tobytes())
            self.prefix_hashes.append(digest.digest())
        if self.crossed is None or step <= self.crossed + RECOVERY_STEPS:
            boxes = [
                p.getAABB(
                    self.base.robot_id, foot, physicsClientId=self.base._connection
                )
                for foot in FOOT_LINKS
            ]
            if self.approach is None and (
                any(hi[0] >= NEAR_X for _, hi in boxes)
                or self.first_manifold_step is not None
            ):
                self.approach = step
            for leg, (lo, _) in enumerate(boxes):
                if self.foot_passages[leg] is None and lo[0] > FAR_X:
                    self.foot_passages[leg] = step
            if (
                self.crossed is None
                and x > FAR_X
                and all(lo[0] > FAR_X for lo, _ in boxes)
            ):
                self.crossed = step
            if x >= 0.5 or self.approach is not None:
                row = [
                    step,
                    x,
                    info["z_position"],
                    info["lin_vel_x"],
                    info["roll"],
                    info["pitch"],
                ]
                for (lo, hi), side in zip(boxes, ("right", "left")):
                    row.extend((lo[0], hi[0], lo[2], int(info[f"{side}_foot_contact"])))
                self.trace.append([round(float(value), 5) for value in row])
        return obs, reward, terminated, truncated, info


def replay(cfg, path, model, seed, height):
    cfg["environment"]["terrain"] = (
        {
            "preset": "obstacles",
            "obstacle_height": height,
            "length": 0.7,
            "randomize": False,
        }
        if height
        else {"preset": "flat"}
    )
    env = wd._evaluation_env(cfg, path, 1)
    try:
        vec = env
        while hasattr(vec, "venv"):
            vec = vec.venv
        base = vec.envs[0].unwrapped
        set_random_seed(seed, using_cuda=False)
        env.seed(seed)
        obs = env.reset()
        bodies = base._terrain_body_ids
        if len(bodies) != int(bool(height)):
            raise RuntimeError(f"Expected a single obstacle or flat, got {bodies}")
        body = bodies[0] if height else None
        if body is not None:
            lo, hi = p.getAABB(body, physicsClientId=base._connection)
            np.testing.assert_allclose([lo[0], hi[0], hi[2]], [NEAR_X, FAR_X, height])
        trace = ObstacleTrace(vec.envs[0], body)
        vec.envs[0] = trace
        end_step = 0
        while True:
            action, _ = model.predict(obs, deterministic=False)
            obs, _, done, infos = env.step(action)
            end_step += 1
            if done[0]:
                break
        reason = infos[0]["termination_reason"]
        crossed = trace.crossed
        return (
            {
                "fell": reason != "time_limit",
                "reason": reason,
                "end_step": end_step,
                "approach_step": trace.approach,
                "foot_passage_steps": trace.foot_passages,
                "cross_step": crossed,
                "survived_60_after_crossing": (
                    None
                    if crossed is None
                    or (reason == "time_limit" and end_step - crossed < RECOVERY_STEPS)
                    else end_step - crossed >= RECOVERY_STEPS
                ),
                "max_torso_x": trace.max_x,
                "first_manifold_step": trace.first_manifold_step,
                "positive_force_contacts": list(trace.contacts.values()),
                "trace": trace.trace,
            },
            trace.prefix_hashes,
            bool(base.sim.limb_collision),
        )
    finally:
        env.close()


def collect(seed, episodes):
    cfg = to_container(load_config(CONFIG, str(DEFAULT_CONFIG_DIR)))
    cfg["seed"] = cfg["environment"]["seed"] = seed
    cfg.setdefault("evaluation", {})["workers"] = 1
    path = Path("outputs") / CONFIG / f"seed_{seed}/checkpoints/final_model.zip"
    model = wd._model_class(cfg).load(str(path), device="cpu")
    records = []
    for index in range(episodes):
        episode_seed = 140000 + 1000 * seed + index
        outcomes, hashes = {}, {}
        for name, height in HEIGHTS.items():
            outcomes[name], hashes[name], limb_collision = replay(
                cfg, path, model, episode_seed, height
            )
        for name in ("2cm", "3cm"):
            common = min(len(hashes[name]), len(hashes["flat"]))
            if (
                not common
                or common != len(hashes[name])
                or hashes[name][:common] != hashes["flat"][:common]
            ):
                raise RuntimeError(
                    f"Unmatched approach in seed {seed}, episode {episode_seed}, {name}"
                )
            if (
                outcomes[name]["first_manifold_step"] is None
                and hashes[name] != hashes["flat"]
            ):
                raise RuntimeError(
                    f"Unmatched no-contact replay in seed {seed}, episode {episode_seed}, {name}"
                )
            outcomes[name]["matched_control_steps"] = common
        records.append({"episode_seed": episode_seed, **outcomes})
        if (index + 1) % 10 == 0:
            print(f"Seed {seed}: {index + 1}/{episodes} triplets", flush=True)
    return {
        "seed": seed,
        "config": CONFIG,
        "limb_collision": limb_collision,
        "checkpoint_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "normalizer_sha256": hashlib.sha256(
            path.with_name("final_model_vecnormalize.pkl").read_bytes()
        ).hexdigest(),
        "trace_columns": TRACE_COLUMNS,
        "records": records,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, required=True, choices=range(21, 26))
    parser.add_argument("--episodes", type=int, default=100)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.episodes < 1:
        parser.error("--episodes must be positive")
    result = collect(args.seed, args.episodes)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_bytes(
        gzip.compress(json.dumps(result, allow_nan=False).encode(), mtime=0)
    )


if __name__ == "__main__":
    main()
