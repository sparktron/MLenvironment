"""Record the registered v20 obstacle test for one seed (v18, v20 and v19).

The rules are the 2026-12-06 v20 pre-registration in
docs/walker_learning_history.md. For each policy this records, on the paired
episode seeds ``8_000_000 + 1000 * seed + index``, exactly what
``walker_v19_evaluation`` records (transfer and forced lift, the single 3 cm
box with its flat arm, and the reverse pulse), except the box pairing check.

Pairing (replaced, as registered). v19 compared the 3 cm arm with its flat
arm bitwise before the first reported contact manifold. Bullet's solver acts
on near-contacts inside its collision margin a tick before
``getContactPoints`` reports them, so two v19 replays diverged early. v20
records, after every physics tick, whether ``getClosestPoints(robot, box,
distance=0.02)`` returns any point. ``first_proximity_step`` is the first
control step in which that happens. The 3 cm arm must reproduce the flat arm
bitwise (action, observation, torso x, z and forward velocity) for every
control step before ``first_proximity_step``, or for the whole episode when
the robot never comes within 0.02 m. A mismatch is recorded as
``approach_matched: false``; the scorer treats it as registered.

The box geometry, crossing and contact definitions are the v14 diagnostic's
(``walker_obstacle_diagnostic.replay``), unchanged. v19 is evaluated as a
reported comparison only.

Usage (one CPU process per seed):
    OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH=scripts \
        python scripts/walker_v20_evaluation.py --seed 21 \
        --out docs/experiments/v20_obstacle_push_protected_2026-12-06/v20_seed_21.json.gz
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pybullet as p
import walker_obstacle_diagnostic as diagnostic
from walker_swing_probe import probe_spec
from walker_v14_evaluation import CONFIGS as _V14_CONFIGS
from walker_v19_evaluation import (
    BOX_HEIGHTS,
    PARTS,
    REVERSE_PROBE,
    _digest,
    _setup,
    reverse_rows,
)
from walker_v14_evaluation import evaluate as transfer_and_lift

CONFIGS = {
    **_V14_CONFIGS,
    # The 2026-12-06 continuation: v19's mix with push at half of episodes.
    "v20": "walker_reward_v20_obstacle_push_protected",
}
POLICIES = ("v18", "v20", "v19")
EPISODES = 200
PROXIMITY_M = 0.02


def registered_episode_base(seed: int) -> int:
    return 8_000_000 + 1000 * seed


class ProximityTrace(diagnostic.ObstacleTrace):
    """The v14 obstacle trace plus a proximity marker and full step hashes."""

    def __init__(self, env, body):
        super().__init__(env, body)
        self.first_proximity_step = None
        self.step_hashes = []

    def sample_tick(self):
        super().sample_tick()
        if self.first_proximity_step is None and p.getClosestPoints(
            self.base.robot_id,
            self.body,
            PROXIMITY_M,
            physicsClientId=self.base._connection,
        ):
            self.first_proximity_step = self.base.step_count + 1

    def step(self, action):
        obs, reward, terminated, truncated, info = super().step(action)
        state = np.asarray(
            [info["x_position"], info["z_position"], info["lin_vel_x"]],
            dtype=np.float64,
        )
        self.step_hashes.append(
            hashlib.sha256(obs.tobytes() + action.tobytes() + state.tobytes()).digest()
        )
        return obs, reward, terminated, truncated, info


def approach_matched(box_hashes, flat_hashes, first_proximity_step) -> bool:
    """The registered proximity pairing check."""
    if first_proximity_step is None:
        return box_hashes == flat_hashes
    n = first_proximity_step - 1
    return (
        len(box_hashes) >= n
        and len(flat_hashes) >= n
        and box_hashes[:n] == flat_hashes[:n]
    )


def replay(cfg, path, model, seed, height):
    """``walker_obstacle_diagnostic.replay`` with the proximity trace."""
    traces = []

    def make_trace(env, body):
        traces.append(ProximityTrace(env, body))
        return traces[-1]

    with patch.object(diagnostic, "ObstacleTrace", make_trace):
        outcome, _, limb_collision = diagnostic.replay(cfg, path, model, seed, height)
    (trace,) = traces
    outcome["first_proximity_step"] = trace.first_proximity_step
    return outcome, trace.step_hashes, limb_collision


def box_records(config_name, seed, episodes, first):
    cfg, path, model = _setup(config_name, seed)
    records, limb_collision = [], None
    for index in range(episodes):
        episode_seed = first + index
        outcomes, hashes = {}, {}
        for name, height in BOX_HEIGHTS.items():
            outcomes[name], hashes[name], limb_collision = replay(
                cfg, path, model, episode_seed, height
            )
        outcomes["3cm"]["approach_matched"] = approach_matched(
            hashes["3cm"], hashes["flat"], outcomes["3cm"]["first_proximity_step"]
        )
        # The flat arm only checks pairing; its contact trace is empty.
        outcomes["flat"].pop("trace")
        records.append({"episode_seed": episode_seed, **outcomes})
        if (index + 1) % 20 == 0:
            print(f"{config_name} {seed} box {index + 1}/{episodes}", flush=True)
    return {"limb_collision": limb_collision, "records": records}


def evaluate(key, seed, episodes, first, parts=PARTS):
    config_name = CONFIGS[key]
    path = Path("outputs") / config_name / f"seed_{seed}/checkpoints/final_model.zip"
    result = {
        "config": config_name,
        "checkpoint_sha256": _digest(path),
        "normalizer_sha256": _digest(path.with_name("final_model_vecnormalize.pkl")),
    }
    if "transfer" in parts:
        recorded = transfer_and_lift(config_name, seed, episodes, first)
        for field in ("checkpoint_sha256", "normalizer_sha256"):
            if recorded[field] != result[field]:
                raise RuntimeError(f"{key} seed {seed}: {field} changed mid-run")
        result["transfer"] = recorded["transfer"]
        result["forced_lift"] = recorded["forced_lift"]
    if "box" in parts:
        result["box"] = box_records(config_name, seed, episodes, first)
        print(config_name, seed, "box done", flush=True)
    if "reverse" in parts:
        result["reverse"] = reverse_rows(config_name, seed, episodes, first)
        print(
            config_name,
            seed,
            "reverse",
            json.dumps(result["reverse"]["summary"]),
            flush=True,
        )
    for field, name in (
        ("checkpoint_sha256", "final_model.zip"),
        ("normalizer_sha256", "final_model_vecnormalize.pkl"),
    ):
        if _digest(path.with_name(name)) != result[field]:
            raise RuntimeError(f"{key} seed {seed}: {name} changed mid-run")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", required=True, type=int, choices=range(21, 26))
    parser.add_argument("--episodes", type=int, default=EPISODES)
    parser.add_argument(
        "--episode-seed-base",
        type=int,
        help="First episode seed (default: the registered 8000000 + 1000 * seed).",
    )
    parser.add_argument("--policies", default=",".join(POLICIES))
    parser.add_argument(
        "--parts",
        default=",".join(PARTS),
        help="Comma-separated subset of transfer,box,reverse (smoke tests only).",
    )
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    if args.episodes < 1:
        parser.error("--episodes must be positive")
    policies = [k.strip() for k in args.policies.split(",") if k.strip()]
    unknown = sorted(set(policies) - set(POLICIES))
    if unknown or not policies:
        parser.error(f"--policies must name some of {POLICIES}; got {unknown}")
    parts = tuple(k.strip() for k in args.parts.split(",") if k.strip())
    if not parts or set(parts) - set(PARTS):
        parser.error(f"--parts must name some of {PARTS}")
    first = (
        registered_episode_base(args.seed)
        if args.episode_seed_base is None
        else args.episode_seed_base
    )
    result = {
        "seed": args.seed,
        "episodes_per_condition": args.episodes,
        "episode_seed_base": first,
        "parts": list(parts),
        "box_heights": BOX_HEIGHTS,
        "proximity_m": PROXIMITY_M,
        "reverse_probe": probe_spec(REVERSE_PROBE),
        "policies": {
            key: evaluate(key, args.seed, args.episodes, first, parts)
            for key in policies
        },
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_bytes(gzip.compress(json.dumps(result).encode(), mtime=0))


if __name__ == "__main__":
    main()
