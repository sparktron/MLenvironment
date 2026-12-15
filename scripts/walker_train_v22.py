"""Train one v22 arm: v21's push teacher with obstacles at a third of workers.

Reuses the v21 callback unchanged; only the config differs. The v21 launcher
keeps its own config constant because the frozen v21 evaluator imports it.
"""

import argparse
from pathlib import Path

from rl_framework.core.config.config import (
    DEFAULT_CONFIG_DIR,
    load_config,
    to_container,
)
from rl_framework.core.training.sb3_runner import train
from walker_train_obstacle_teacher import BASELINE, PushTeacher

CONFIG = "walker_reward_v22_teacher_obstacle_third"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, required=True, choices=range(21, 26))
    parser.add_argument("--arm", required=True, choices=("control", "teacher"))
    parser.add_argument("--smoke-dir", type=Path)
    args = parser.parse_args()
    cfg = to_container(load_config(CONFIG, str(DEFAULT_CONFIG_DIR)))
    cfg["experiment_name"] = f"{CONFIG}_{args.arm}"
    cfg["seed"] = cfg["environment"]["seed"] = args.seed
    if args.smoke_dir is not None:
        cfg["output"]["base_dir"] = str(args.smoke_dir)
        cfg["training"]["total_timesteps"] = (
            2 * cfg["training"]["num_envs"] * cfg["training"]["n_steps"]
        )
    if (
        Path(cfg["output"]["base_dir"]) / cfg["experiment_name"] / f"seed_{args.seed}"
    ).exists():
        raise FileExistsError("This arm and seed already have an output directory")
    source = (
        Path("outputs") / BASELINE / f"seed_{args.seed}/checkpoints/final_model.zip"
    )
    callback = PushTeacher(
        source, cfg["training"]["terrain_worker_counts"], args.arm == "teacher"
    )
    train(cfg, resume_from=source, extra_callbacks=[callback])


if __name__ == "__main__":
    main()
