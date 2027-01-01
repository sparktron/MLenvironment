from __future__ import annotations

import json
from copy import deepcopy
from hashlib import file_digest
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any

from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.vec_env import VecEnv

from rl_framework.core.config.config_merge import set_nested
from rl_framework.core.training.rollout_metrics import rollout_metric
from rl_framework.core.utils.checkpoint import curriculum_path_for_model, model_zip_path


class CurriculumCallback(BaseCallback):
    """SB3 callback that adjusts environment difficulty based on training progress.

    At the end of each rollout, reads the mean episode reward from the logger.
    When the metric exceeds *level_up_threshold* for the current level, bumps
    ``curriculum.level`` and applies the matching parameter overrides defined
    in the *level_params* mapping.

    Parameters
    ----------
    curriculum_cfg:
        The ``curriculum`` section of the experiment YAML, expected to contain::

            enabled: true
            level_up_threshold: 150.0   # default threshold applied to all levels
            # Optional per-level thresholds (take priority over the default):
            level_up_thresholds:
              0: 100.0   # threshold to leave level 0
              1: 150.0
              2: 200.0
            # Optional conjunctive behavior gates. When present for a level,
            # these replace the single metric/threshold check.
            level_up_conditions:
              0:
                rollout/ep_len_mean: {min: 700}
                walker/fall_rate: {max: 0.1}
            max_level: 3
            level_params:
              1:
                reward.target_velocity: 1.0
                termination.min_height: 0.35
              2:
                reward.target_velocity: 1.5
                termination.min_height: 0.30
              3:
                reward.target_velocity: 2.0
                termination.min_height: 0.25

    env_cfg:
        A *mutable* reference to the environment config dict so that changes
        are reflected on subsequent ``env.reset()`` calls.  Live env objects
        are also updated immediately via ``env_method("update_live_params")``.
    verbose:
        Verbosity level (0 = silent, 1 = level-up messages).
    """

    def __init__(
        self,
        curriculum_cfg: dict[str, Any],
        env_cfg: dict[str, Any],
        verbose: int = 0,
        *,
        state_path: Path | None = None,
    ):
        super().__init__(verbose)
        self._cur_cfg = curriculum_cfg
        self._env_cfg = env_cfg
        self._state_path = state_path
        self._applied_overrides: dict[str, Any] = {}
        self._level = int(curriculum_cfg.get("level", 0))
        self._default_threshold = float(curriculum_cfg.get("level_up_threshold", 150.0))
        self._per_level_thresholds: dict[int, float] = {
            int(k): float(v)
            for k, v in curriculum_cfg.get("level_up_thresholds", {}).items()
        }
        self._max_level = int(curriculum_cfg.get("max_level", 3))
        # Metric driving level-ups. Defaults to the walker's episode-reward mean;
        # the arena gates on a win-rate metric logged by ArenaMetricsCallback
        # (e.g. "arena/agent_0_win_rate"), which has no Monitor ep_rew_mean.
        self._metric = str(curriculum_cfg.get("metric", "rollout/ep_rew_mean"))
        # Suppress level-ups until this many timesteps have elapsed. For the
        # arena self-play setup the league is empty (opponent = random actions)
        # until the first snapshot lands, so an early win rate reflects beating
        # noise, not skill. Gating on warmup_steps >= snapshot_freq stops the
        # curriculum from ramping difficulty against a random opponent.
        self._warmup_steps = int(curriculum_cfg.get("warmup_steps", 0))
        self._level_params: dict[int, dict[str, Any]] = {
            int(k): v for k, v in curriculum_cfg.get("level_params", {}).items()
        }
        self._level_up_conditions: dict[int, dict[str, dict[str, float]]] = {
            int(level): {
                str(metric): {
                    str(bound): float(value) for bound, value in bounds.items()
                }
                for metric, bounds in conditions.items()
            }
            for level, conditions in curriculum_cfg.get(
                "level_up_conditions", {}
            ).items()
        }

    # ------------------------------------------------------------------
    def _on_step(self) -> bool:
        return True

    def _on_rollout_end(self) -> None:
        """Check after every rollout whether performance warrants a level bump."""
        if self._level >= self._max_level:
            return

        # Hold off until the warmup window has elapsed (e.g. until the self-play
        # league has real opponents rather than a random fallback).
        if self.num_timesteps < self._warmup_steps:
            return

        conditions = self._level_up_conditions.get(self._level)
        if conditions:
            observed: dict[str, float] = {}
            for metric, bounds in conditions.items():
                value = rollout_metric(self.model, self.logger, metric)
                if value is None:
                    return
                if "min" in bounds and value < bounds["min"]:
                    return
                if "max" in bounds and value > bounds["max"]:
                    return
                observed[metric] = value
            detail = ", ".join(
                f"{metric}={value:.3f}" for metric, value in observed.items()
            )
        else:
            # Resolve the configured metric (ep_rew_mean for the walker via
            # the model's ep_info_buffer, arena metrics via the logger).
            metric_value = rollout_metric(self.model, self.logger, self._metric)
            if metric_value is None:
                return
            threshold = self._per_level_thresholds.get(
                self._level, self._default_threshold
            )
            if metric_value < threshold:
                return
            detail = f"{self._metric}={metric_value:.3f}"

        next_level = self._level + 1
        self._apply_level_params(next_level)
        self._level = next_level
        self._cur_cfg["level"] = self._level
        if self._state_path is not None:
            self._write_state(self._state_path)
        if self.verbose >= 1:
            print(f"[CurriculumCallback] Level up -> {self._level}  ({detail})")

    def _apply_level_params(self, level: int) -> None:
        overrides = self._level_params.get(level, {})
        if overrides:
            self._apply_overrides(overrides, self.model.get_env())
            self._applied_overrides.update(deepcopy(overrides))

    def _apply_overrides(self, overrides: dict[str, Any], vec_env: VecEnv | None) -> None:
        """Apply overrides across workers and to the run's environment config."""
        if not overrides:
            return
        if vec_env is not None:
            vec_env.env_method("update_live_params", overrides)
        for dotted_key, value in overrides.items():
            set_nested(self._env_cfg, dotted_key, deepcopy(value), strict=False)

    def _write_state(self, path: Path, *, model_digest: str | None = None) -> None:
        state: dict[str, Any] = {"level": self._level, "overrides": self._applied_overrides}
        if model_digest is not None:
            state["model_sha256"] = model_digest
        tmp = NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False)
        try:
            temp_path = Path(tmp.name)
            with tmp:
                json.dump(state, tmp, indent=2)
            temp_path.replace(path)
        finally:
            Path(tmp.name).unlink(missing_ok=True)

    def save_checkpoint(self, model_path: str | Path) -> None:
        """Write the curriculum state associated with a saved model."""
        with model_zip_path(model_path).open("rb") as model:
            digest = file_digest(model, "sha256").hexdigest()
        self._write_state(curriculum_path_for_model(model_path), model_digest=digest)

    def restore_checkpoint(self, model_path: str | Path, vec_env: VecEnv) -> None:
        """Restore the model's curriculum before SB3 resets the training workers."""
        path = curriculum_path_for_model(model_path)
        try:
            state = json.loads(path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            if self.verbose >= 1:
                print(
                    "[CurriculumCallback] No saved curriculum state, "
                    f"starting from configured level {self._level}."
                )
            return
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid curriculum state in {path}") from exc

        if (
            not isinstance(state, dict)
            or type(state.get("level")) is not int
            or not isinstance(state.get("overrides"), dict)
        ):
            raise ValueError(f"Invalid curriculum state in {path}")
        with model_zip_path(model_path).open("rb") as model:
            digest = file_digest(model, "sha256").hexdigest()
        if state.get("model_sha256") != digest:
            raise ValueError(f"Curriculum state in {path} does not match its checkpoint")
        self._apply_overrides(state["overrides"], vec_env)
        self._applied_overrides = state["overrides"]
        self._level = state["level"]
        self._cur_cfg["level"] = self._level
        if self.verbose >= 1:
            print(f"[CurriculumCallback] Restored level {self._level} from {path}")

    @property
    def current_level(self) -> int:
        return self._level
