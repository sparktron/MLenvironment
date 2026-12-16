"""Run the matched repeated-3-cm continuation with an optional v18 teacher."""

import argparse
import pickle
from pathlib import Path

import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.vec_env import VecNormalize
from torch.distributions import kl_divergence

from rl_framework.core.config.config import (
    DEFAULT_CONFIG_DIR,
    load_config,
    to_container,
)
from rl_framework.core.training.sb3_runner import train

CONFIG = "walker_reward_v21_obstacle_matched"
BASELINE = "walker_reward_v18_swing_perturbation_continuation"
TEACHER_LR = 3e-4
TEACHER_UPDATES_PER_ROLLOUT = 4


class PushTeacher(BaseCallback):
    """Check exposure in both arms and apply teacher updates between rollouts."""

    def __init__(
        self,
        source: Path,
        counts: list[int],
        use_teacher: bool,
        updates_per_rollout: int = TEACHER_UPDATES_PER_ROLLOUT,
    ):
        super().__init__()
        if updates_per_rollout < 1:
            raise ValueError("updates_per_rollout must be at least 1")
        self.updates_per_rollout = updates_per_rollout
        self.terrains = (
            ["push_recovery"] * counts[0]
            + ["uneven"] * counts[1]
            + ["obstacles"] * counts[2]
        )
        self.push_workers = counts[0]
        self.sample_count = 0
        self.pushes_applied = 0
        self.raw_push_obs: list[np.ndarray] = []
        self.previous_obs: np.ndarray | None = None
        self.normalizer: VecNormalize | None = None
        self.teacher: PPO | None = None
        self.teacher_normalizer: VecNormalize | None = None
        self.optimizer: torch.optim.Adam | None = None
        self.source = source
        self.use_teacher = use_teacher

    def _on_training_start(self) -> None:
        if self.use_teacher:
            self.normalizer = self.model.get_vec_normalize_env()
            if self.normalizer is None:
                raise RuntimeError("Teacher matching requires VecNormalize")
            self.teacher = PPO.load(str(self.source), device=self.model.device)
            self.teacher.policy.set_training_mode(False)
            # This sidecar belongs to the locally verified source checkpoint.
            with self.source.with_name("final_model_vecnormalize.pkl").open(
                "rb"
            ) as stream:
                self.teacher_normalizer = pickle.load(stream)
            self.optimizer = torch.optim.Adam(
                self.model.policy.parameters(), lr=TEACHER_LR
            )

    def _on_rollout_start(self) -> None:
        self._match_actions()
        if self.normalizer is not None:
            self.previous_obs = self.normalizer.get_original_obs()[: self.push_workers]

    def _on_step(self) -> bool:
        infos = self.locals["infos"]
        if [info["terrain_preset"] for info in infos] != self.terrains:
            raise RuntimeError("A rollout worker changed its assigned terrain")
        self.sample_count += self.push_workers
        self.pushes_applied += sum(
            bool(info["push_applied"]) for info in infos[: self.push_workers]
        )
        if self.normalizer is not None:
            assert self.previous_obs is not None
            self.raw_push_obs.append(self.previous_obs)
            self.previous_obs = self.normalizer.get_original_obs()[: self.push_workers]
        self.logger.record("experiment/push_transitions", self.sample_count)
        self.logger.record("experiment/push_pulses", self.pushes_applied)
        return True

    def _match_actions(self) -> None:
        if not self.raw_push_obs:
            return
        assert self.teacher is not None and self.teacher_normalizer is not None
        assert self.normalizer is not None and self.optimizer is not None
        raw_obs = np.concatenate(self.raw_push_obs)
        self.raw_push_obs.clear()
        device = self.model.device
        teacher_input = torch.as_tensor(
            self.teacher_normalizer.normalize_obs(raw_obs), device=device
        )
        student_input = torch.as_tensor(
            self.normalizer.normalize_obs(raw_obs), device=device
        )
        policy = self.model.policy
        was_training = policy.training
        policy.set_training_mode(True)
        try:
            with torch.no_grad():
                target = self.teacher.policy.get_distribution(
                    teacher_input
                ).distribution
            for _ in range(self.updates_per_rollout):
                student = policy.get_distribution(student_input).distribution
                loss = kl_divergence(target, student).sum(-1).mean()
                if not torch.isfinite(loss):
                    raise RuntimeError("Nonfinite push teacher KL")
                self.optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(policy.parameters(), 0.5)
                self.optimizer.step()
            with torch.no_grad():
                student = policy.get_distribution(student_input).distribution
                kl_after = kl_divergence(target, student).sum(-1).mean()
            self.logger.record("experiment/push_teacher_kl", kl_after.item())
        finally:
            policy.set_training_mode(was_training)

    def _on_training_end(self) -> None:
        self._match_actions()
        print(
            f"Push transitions: {self.sample_count}; push pulses: {self.pushes_applied}",
            flush=True,
        )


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
