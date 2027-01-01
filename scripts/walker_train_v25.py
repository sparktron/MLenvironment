"""Train one v25 run: v24's continuation with half the workers on obstacles.

Registered in docs/walker_learning_history.md (2026-12-25). The only change
from v24 is the config's terrain_worker_counts (8 push / 4 uneven / 12
obstacle). As in v24, the run resumes from the v23 final model with v18 as push
teacher, both checked against v23's committed manifest, and a full run refuses
uncommitted changes under `src/` or `scripts/`. It also refuses to start if the
training code differs from the commit v24 trained at.
"""

import argparse
import subprocess
from pathlib import Path

from rl_framework.core.config.config import (
    DEFAULT_CONFIG_DIR,
    load_config,
    to_container,
)
from rl_framework.core.training.sb3_runner import train
from walker_train_obstacle_teacher import PushTeacher
from walker_train_v23 import UPDATES_PER_ROLLOUT
from walker_train_v24 import sources
from walker_v23r_evaluation import ROOT, code_commit

CONFIG = EXPERIMENT = "walker_reward_v25_obstacle_half"
V24_COMMIT = "9726fc3"  # the commit v24 trained at
TRAINING_CODE = ("src", "scripts/walker_train_obstacle_teacher.py")
CONFIG_FILE = f"src/rl_framework/configs/experiments/{CONFIG}.yaml"


def check_training_code(commit=V24_COMMIT, allowed=(CONFIG_FILE,)):
    """Refuse training code that differs from `commit`, other than `allowed`."""
    changed = subprocess.run(
        ["git", "diff", "--name-only", commit, "--", *TRAINING_CODE],
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.split()
    changed = [name for name in changed if name not in allowed]
    if changed:
        raise RuntimeError(f"Training code changed since {commit}: {changed}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, required=True, choices=range(21, 26))
    parser.add_argument("--smoke-dir", type=Path)
    args = parser.parse_args()
    commit = code_commit(require_clean=args.smoke_dir is None)
    check_training_code()
    cfg = to_container(load_config(CONFIG, str(DEFAULT_CONFIG_DIR)))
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
