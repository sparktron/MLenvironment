"""Train one v23 run: v22's mix with a quarter-strength push teacher.

The config, starting checkpoints and callback are v22's. The only change is
one teacher update per completed rollout instead of four, at the same
learning rate. Outputs go to a new experiment name so v22's arms stay intact.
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
from walker_train_v22 import CONFIG as V22_CONFIG

ARM = "weak_teacher"
EXPERIMENT = f"{V22_CONFIG}_{ARM}"
UPDATES_PER_ROLLOUT = 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, required=True, choices=range(21, 26))
    parser.add_argument("--smoke-dir", type=Path)
    args = parser.parse_args()
    cfg = to_container(load_config(V22_CONFIG, str(DEFAULT_CONFIG_DIR)))
    cfg["experiment_name"] = EXPERIMENT
    cfg["seed"] = cfg["environment"]["seed"] = args.seed
    if args.smoke_dir is not None:
        cfg["output"]["base_dir"] = str(args.smoke_dir)
        cfg["training"]["total_timesteps"] = (
            2 * cfg["training"]["num_envs"] * cfg["training"]["n_steps"]
        )
    if (
        Path(cfg["output"]["base_dir"]) / cfg["experiment_name"] / f"seed_{args.seed}"
    ).exists():
        raise FileExistsError("This seed already has an output directory")
    source = (
        Path("outputs") / BASELINE / f"seed_{args.seed}/checkpoints/final_model.zip"
    )
    callback = PushTeacher(
        source,
        cfg["training"]["terrain_worker_counts"],
        use_teacher=True,
        updates_per_rollout=UPDATES_PER_ROLLOUT,
    )
    train(cfg, resume_from=source, extra_callbacks=[callback])


if __name__ == "__main__":
    main()
