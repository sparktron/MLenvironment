"""Train one v24 run: another 5M steps from v23 under v23's settings.

Registered in docs/walker_learning_history.md (2026-12-22). The config and the
one teacher update per rollout are v23's. The run resumes from the v23 final
model, while the push teacher stays v18, so the two paths are kept separate.
Both checkpoints must match v23's committed manifest, and a full run refuses
uncommitted changes under `src/` or `scripts/`.
"""

import argparse
from pathlib import Path

from rl_framework.core.config.config import (
    DEFAULT_CONFIG_DIR,
    load_config,
    to_container,
)
from rl_framework.core.training.sb3_runner import train
from walker_train_obstacle_teacher import PushTeacher
from walker_train_v22 import CONFIG as V22_CONFIG
from walker_train_v23 import UPDATES_PER_ROLLOUT
from walker_v23_evaluation import checkpoint, hashes
from walker_v23r_evaluation import code_commit
from walker_v23r_score import registered_hashes

EXPERIMENT = "walker_reward_v24_weak_teacher_continuation"
RESUME = "weak_teacher"  # v23's name in its evaluator and manifest
TEACHER = "v18"


def sources(seed):
    """Return (model to resume, push teacher), verified against v23's manifest."""
    registered = registered_hashes()[str(seed)]
    paths = []
    for policy in (RESUME, TEACHER):
        path = checkpoint(policy, seed)
        if hashes(path) != registered[policy]:
            raise ValueError(f"seed {seed}: {policy} is not the registered model")
        paths.append(path)
    return tuple(paths)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, required=True, choices=range(21, 26))
    parser.add_argument("--smoke-dir", type=Path)
    args = parser.parse_args()
    commit = code_commit(require_clean=args.smoke_dir is None)
    cfg = to_container(load_config(V22_CONFIG, str(DEFAULT_CONFIG_DIR)))
    cfg["experiment_name"] = EXPERIMENT
    cfg["seed"] = cfg["environment"]["seed"] = args.seed
    if args.smoke_dir is not None:
        cfg["output"]["base_dir"] = str(args.smoke_dir)
        cfg["training"]["total_timesteps"] = (
            2 * cfg["training"]["num_envs"] * cfg["training"]["n_steps"]
        )
    if (Path(cfg["output"]["base_dir"]) / EXPERIMENT / f"seed_{args.seed}").exists():
        raise FileExistsError("This seed already has an output directory")
    resume, teacher = sources(args.seed)
    print(f"Commit {commit}; resuming {resume}; push teacher {teacher}", flush=True)
    callback = PushTeacher(
        teacher,
        cfg["training"]["terrain_worker_counts"],
        use_teacher=True,
        updates_per_rollout=UPDATES_PER_ROLLOUT,
    )
    train(cfg, resume_from=resume, extra_callbacks=[callback])


if __name__ == "__main__":
    main()
