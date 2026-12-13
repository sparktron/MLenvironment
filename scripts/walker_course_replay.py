"""Annotate the registered v20 repeated 3 cm rollouts with per-box events."""

import argparse
import gzip
import json
from pathlib import Path
from unittest.mock import patch

import gymnasium as gym
import pybullet as p
from stable_baselines3.common.utils import set_random_seed

from rl_framework.physics.locomotion.robot import FOOT_LINKS
from walker_obstacle_diagnostic import contact_kind
from walker_v14_evaluation import TERRAINS, transfer_rows, wd
from walker_v19_evaluation import _digest, _setup
from walker_v20_evaluation import CONFIGS, EPISODES, registered_episode_base

COURSE = "obstacles_3cm"
POLICIES = ("v18", "v20")
EVIDENCE = Path("docs/experiments/v20_obstacle_push_protected_2026-12-06")


class CourseTrace(gym.Wrapper):
    def __init__(self, env):
        super().__init__(env)
        self.base = env.unwrapped
        self.boxes = {}
        self.episodes = []

    def reset(self, **kwargs):
        result = self.env.reset(**kwargs)
        cid = self.base._connection
        boxes = sorted(
            (p.getAABB(body, physicsClientId=cid), body)
            for body in self.base._terrain_body_ids
        )
        if len(boxes) < 2:
            raise RuntimeError("Expected the repeated obstacle course")
        self.boxes = {
            body: {
                "bounds": bounds,
                "reached": None,
                "cleared": None,
                "overlap": False,
                "contacts": {},
            }
            for bounds, body in boxes
        }
        return result

    def sample_contacts(self):
        step = self.base.step_count + 1
        for contact in p.getContactPoints(
            bodyA=self.base.robot_id, physicsClientId=self.base._connection
        ):
            box = self.boxes.get(contact[2])
            if box is None or contact[9] <= 0:
                continue
            kind = contact_kind(contact, self.base)
            box["contacts"].setdefault(kind, step)
            box["overlap"] = True
            if box["reached"] is None:
                box["reached"] = step

    def step(self, action):
        physics_step = p.stepSimulation

        def record_tick(*args, **kwargs):
            physics_step(*args, **kwargs)
            self.sample_contacts()

        with patch.object(p, "stepSimulation", record_tick):
            obs, reward, terminated, truncated, info = self.env.step(action)

        step = self.base.step_count
        x = float(info["x_position"])
        cid = self.base._connection
        feet = [
            p.getAABB(self.base.robot_id, foot, physicsClientId=cid)
            for foot in FOOT_LINKS
        ]
        front = max(hi[0] for _, hi in feet)
        back = min(x, *(lo[0] for lo, _ in feet))
        for box in self.boxes.values():
            (near, left, _), (far, right, _) = box["bounds"]
            if box["reached"] is None and front >= near:
                box["reached"] = step
            if not box["overlap"] and any(
                hi[0] >= near and lo[0] <= far and hi[1] >= left and lo[1] <= right
                for lo, hi in feet
            ):
                box["overlap"] = True
            if box["cleared"] is None and back > far:
                box["cleared"] = step
            if box["reached"] is None:
                break

        if terminated or truncated:
            _, y, _ = p.getBasePositionAndOrientation(
                self.base.robot_id, physicsClientId=cid
            )[0]
            self.episodes.append(
                {
                    "end_step": step,
                    "terminal_x": x,
                    "terminal_y": float(y),
                    "reason": info["termination_reason"],
                    "boxes": list(self.boxes.values()),
                }
            )
        return obs, reward, terminated, truncated, info


def replay(policy, seed, episodes, reference):
    cfg, path, model = _setup(CONFIGS[policy], seed)
    for field, artifact in (
        ("checkpoint_sha256", path),
        ("normalizer_sha256", path.with_name("final_model_vecnormalize.pkl")),
    ):
        if _digest(artifact) != reference[field]:
            raise RuntimeError(f"{policy} seed {seed}: registered {field} differs")
    first = registered_episode_base(seed)
    terrain = TERRAINS[COURSE]
    cfg["environment"]["terrain"] = terrain
    set_random_seed(first, using_cuda=False)
    env = wd._evaluation_env(cfg, path, 1)
    try:
        vec = env
        while hasattr(vec, "venv"):
            vec = vec.venv
        trace = CourseTrace(vec.envs[0])
        vec.envs[0] = trace
        rows = transfer_rows(env, model, first, episodes, terrain)
    finally:
        env.close()
    expected = reference["transfer"][COURSE]["rows"][:episodes]
    for row, prior in zip(rows, expected, strict=True):
        if row != prior:
            raise RuntimeError(
                f"{policy} seed {seed}: registered episode differs: {row} vs {prior}"
            )
    return [{**row, **events} for row, events in zip(rows, trace.episodes, strict=True)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, choices=range(21, 26), required=True)
    parser.add_argument(
        "--episodes", type=int, choices=range(1, EPISODES + 1), default=EPISODES
    )
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    source = EVIDENCE / f"v20_seed_{args.seed}.json.gz"
    with gzip.open(source, "rt") as stream:
        reference = json.load(stream)["policies"]
    records = {}
    for policy in POLICIES:
        records[policy] = replay(policy, args.seed, args.episodes, reference[policy])
        print(
            f"{policy} seed {args.seed}: {args.episodes} registered rows matched",
            flush=True,
        )
    for left, right in zip(*records.values(), strict=True):
        if left["episode_seed"] != right["episode_seed"] or [
            box["bounds"] for box in left["boxes"]
        ] != [box["bounds"] for box in right["boxes"]]:
            raise RuntimeError("Paired policies received different course layouts")
    result = {
        "seed": args.seed,
        "source_sha256": _digest(source),
        "checkpoints": {
            policy: {
                field: reference[policy][field]
                for field in ("checkpoint_sha256", "normalizer_sha256")
            }
            for policy in POLICIES
        },
        "policies": records,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_bytes(
        gzip.compress(json.dumps(result, allow_nan=False).encode(), mtime=0)
    )


if __name__ == "__main__":
    main()
