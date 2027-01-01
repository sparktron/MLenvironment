"""Train one v26 run: v25 continued with four workers on stronger pushes.

Registered in docs/walker_learning_history.md (2026-12-30). The two arms differ
only in the push force of the second worker group: 375 N (`strong`) or 180 N
(`control`). Both resume from the seed-matched v25 final model. The v18 push
teacher acts on the first group only (8 workers at 180 N). Both checkpoints must
match their committed manifests, and a full run refuses uncommitted changes
under `src/` or `scripts/`, or training code that differs from v25's.
"""

import argparse
import hashlib
import json
from pathlib import Path

from rl_framework.core.config.config import (
    DEFAULT_CONFIG_DIR,
    load_config,
    to_container,
)
from rl_framework.core.training.sb3_runner import train
from walker_train_obstacle_teacher import PushTeacher
from walker_train_v23 import UPDATES_PER_ROLLOUT
from walker_train_v24 import sources as v24_sources
from walker_train_v25 import check_training_code
from walker_v23_evaluation import hashes
from walker_v23r_evaluation import ROOT, code_commit
from walker_v25_evaluation import checkpoint

# arm -> config name, which is also the output experiment name
ARMS = {
    "strong": "walker_reward_v26_strong_push",
    "control": "walker_reward_v26_strong_push_control",
}
V25_COMMIT = "da6290f"  # the commit v25 trained at
CONFIG_FILES = tuple(
    f"src/rl_framework/configs/experiments/{name}.yaml" for name in ARMS.values()
)
V25_MANIFEST = ROOT / "docs/experiments/v25_obstacle_half/checkpoints.json"
V25_MANIFEST_SHA256 = "4707802ef815529ceb6c876376b7632cf2dd2db3876766b2c3cb148a5c376fa4"


def registered_hashes():
    data = V25_MANIFEST.read_bytes()
    if hashlib.sha256(data).hexdigest() != V25_MANIFEST_SHA256:
        raise ValueError("The v25 checkpoint manifest differs from the registered one")
    return json.loads(data)


def sources(seed):
    """Return (v25 model to resume, v18 push teacher), both verified."""
    resume = checkpoint("v25", seed)
    if hashes(resume) != registered_hashes()[str(seed)]["v25"]:
        raise ValueError(f"seed {seed}: v25 is not the registered model")
    return resume, v24_sources(seed)[1]


def push_teacher(teacher, cfg):
    """v25's teacher, with its terrain check covering every worker group."""
    counts = cfg["training"]["terrain_worker_counts"]
    callback = PushTeacher(
        teacher, counts, use_teacher=True, updates_per_rollout=UPDATES_PER_ROLLOUT
    )
    # PushTeacher assumes three groups; v26 has a second push group.
    callback.terrains = [
        terrain["preset"]
        for terrain, count in zip(
            cfg["environment"]["terrain"]["mix"], counts, strict=True
        )
        for _ in range(count)
    ]
    return callback


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, required=True, choices=range(21, 26))
    parser.add_argument("--arm", required=True, choices=ARMS)
    parser.add_argument("--smoke-dir", type=Path)
    args = parser.parse_args()
    name = ARMS[args.arm]
    commit = code_commit(require_clean=args.smoke_dir is None)
    check_training_code(V25_COMMIT, CONFIG_FILES)
    cfg = to_container(load_config(name, str(DEFAULT_CONFIG_DIR)))
    cfg["seed"] = cfg["environment"]["seed"] = args.seed
    if args.smoke_dir is not None:
        cfg["output"]["base_dir"] = str(args.smoke_dir)
        cfg["training"]["total_timesteps"] = (
            2 * cfg["training"]["num_envs"] * cfg["training"]["n_steps"]
        )
    if (Path(cfg["output"]["base_dir"]) / name / f"seed_{args.seed}").exists():
        raise FileExistsError("This arm and seed already have an output directory")
    resume, teacher = sources(args.seed)
    print(f"Commit {commit}; resuming {resume}; push teacher {teacher}", flush=True)
    train(cfg, resume_from=resume, extra_callbacks=[push_teacher(teacher, cfg)])


if __name__ == "__main__":
    main()
