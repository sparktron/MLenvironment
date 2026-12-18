from __future__ import annotations

from rl_framework.physics.locomotion.velocity_target_ramp_callback import VelocityTargetRampCallback


class _Env:
    def __init__(self) -> None:
        self.calls: list[dict[str, float]] = []

    def env_method(self, _method: str, params: dict[str, float]) -> None:
        self.calls.append(params)


class _Model:
    def __init__(self, env: _Env) -> None:
        self._env = env
        self.logger = _Logger()

    def get_env(self) -> _Env:
        return self._env


class _Logger:
    def record(self, _key: str, _value: float) -> None:
        pass


def test_velocity_ramp_measures_elapsed_continuation_steps() -> None:
    callback = VelocityTargetRampCallback(start=0.15, end=0.25, ramp_steps=50_000)
    env = _Env()
    callback.init_callback(_Model(env))
    callback.num_timesteps = 100_000
    callback._on_training_start()

    callback.num_timesteps = 125_000
    callback._on_rollout_end()

    assert env.calls == [{"reward.target_velocity": 0.2}]


def test_velocity_ramp_rescales_sigma_with_the_moving_target() -> None:
    """A fixed sigma makes the Gaussian unreachable once the target moves.

    At sigma 0.10 with the target ramped to 1.0 the reward at 0.6 m/s is
    3.3e-4, so the velocity gradient vanishes mid-ramp. Scaling sigma with the
    target keeps the basin of attraction proportional.
    """
    callback = VelocityTargetRampCallback(
        start=0.15, end=1.0, ramp_steps=100_000, sigma_fraction=0.5
    )
    env = _Env()
    callback.init_callback(_Model(env))
    callback.num_timesteps = 0
    callback._on_training_start()

    callback.num_timesteps = 100_000
    callback._on_rollout_end()

    assert env.calls == [{"reward.target_velocity": 1.0, "reward.velocity_sigma": 0.5}]


def test_velocity_ramp_omits_sigma_when_not_requested() -> None:
    """clipped_linear has no sigma, so the ramp must not invent one."""
    callback = VelocityTargetRampCallback(start=0.15, end=1.0, ramp_steps=100_000)
    env = _Env()
    callback.init_callback(_Model(env))
    callback.num_timesteps = 0
    callback._on_training_start()

    callback.num_timesteps = 100_000
    callback._on_rollout_end()

    assert env.calls == [{"reward.target_velocity": 1.0}]


def test_ramp_end_env_config_scores_at_ramp_end() -> None:
    from rl_framework.physics.locomotion.velocity_target_ramp_callback import (
        ramp_end_env_config,
    )

    env_cfg = {"type": "walker_bullet", "reward": {"target_velocity": 0.15}}
    plain = ramp_end_env_config(env_cfg, {})
    assert plain is env_cfg

    ramp = {"velocity_target_ramp": {"start": 0.15, "end": 1.0, "ramp_steps": 10}}
    scored = ramp_end_env_config(env_cfg, ramp)
    assert scored["reward"] == {"target_velocity": 1.0}
    assert env_cfg["reward"] == {"target_velocity": 0.15}

    ramp["velocity_target_ramp"]["sigma_fraction"] = 0.2
    assert ramp_end_env_config(env_cfg, ramp)["reward"]["velocity_sigma"] == 0.2


def test_evaluation_env_config_hook_dispatches_by_task() -> None:
    from rl_framework.core.registry import evaluation_env_config

    ramp = {"velocity_target_ramp": {"start": 0.15, "end": 1.0, "ramp_steps": 10}}
    walker = {"type": "walker_bullet", "reward": {"target_velocity": 0.15}}
    assert evaluation_env_config(walker, ramp)["reward"]["target_velocity"] == 1.0
    assert evaluation_env_config(walker, None) is walker
    arena = {"type": "organism_arena_parallel"}
    scored_arena = evaluation_env_config(arena, {**ramp, "gamma": 0.95})
    assert scored_arena["reward"] == {"approach_discount": 0.95}
    assert "reward" not in arena


def test_walker_evaluation_env_reports_ramp_end_target(tmp_path) -> None:
    import numpy as np

    from rl_framework.core.config.config import (
        DEFAULT_CONFIG_DIR,
        load_config,
        to_container,
    )
    from rl_framework.physics.locomotion.analysis import walker_diagnostics as wd

    cfg = to_container(load_config("walker_reward_v9_flight_cost", str(DEFAULT_CONFIG_DIR)))
    assert cfg["environment"]["reward"]["target_velocity"] == 0.15
    cfg.setdefault("evaluation", {})["workers"] = 1
    env = wd._evaluation_env(cfg, tmp_path / "missing.zip", 1)
    try:
        env.reset()
        _, _, _, infos = env.step(np.zeros((1, 10)))
    finally:
        env.close()
    assert infos[0]["target_velocity"] == 1.0
    assert cfg["environment"]["reward"]["target_velocity"] == 0.15
