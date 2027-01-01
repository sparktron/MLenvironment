from copy import deepcopy
from types import SimpleNamespace

import gymnasium as gym
import pytest
from stable_baselines3 import PPO, SAC, TD3
from torch import nn

from rl_framework.core.config.config import validate_experiment_config
from rl_framework.core.training.sb3_runner import build_model


def _config(algorithm, **training):
    return {
        "experiment_name": "policy_kwargs",
        "seed": 21,
        "output": {"base_dir": "outputs"},
        "environment": {"type": "walker_bullet"},
        "training": {
            "algorithm": algorithm,
            "total_timesteps": 64,
            "device": "cpu",
            "n_steps": 32,
            "batch_size": 16,
            "buffer_size": 128,
            **training,
        },
    }


@pytest.mark.parametrize("algorithm", [PPO, SAC, TD3])
def test_policy_kwargs_build_real_models(tmp_path, algorithm):
    cfg = _config(
        algorithm.__name__,
        policy_kwargs={"net_arch": [16, 8], "activation_fn": "torch.nn.ELU"},
    )
    original = deepcopy(cfg)
    validate_experiment_config(cfg)
    env = gym.make("Pendulum-v1")
    try:
        model = build_model(
            cfg,
            cfg["training"],
            algorithm.__name__,
            algorithm,
            env,
            SimpleNamespace(logs_dir=tmp_path),
            None,
        )
        layers = list(model.policy.modules())
        assert any(isinstance(layer, nn.ELU) for layer in layers)
        assert (
            next(layer for layer in layers if isinstance(layer, nn.Linear)).out_features
            == 16
        )
        assert cfg == original
    finally:
        env.close()


def test_ppo_preserves_shorthand_with_other_policy_kwargs(tmp_path):
    cfg = _config(
        "PPO",
        net_arch=[16, 8],
        log_std_init=-0.5,
        policy_kwargs={"activation_fn": "Tanh", "ortho_init": False},
    )
    validate_experiment_config(cfg)
    env = gym.make("Pendulum-v1")
    try:
        model = build_model(
            cfg,
            cfg["training"],
            "PPO",
            PPO,
            env,
            SimpleNamespace(logs_dir=tmp_path),
            None,
        )
        assert model.policy_kwargs == {
            "net_arch": {"pi": [16, 8], "vf": [16, 8]},
            "log_std_init": -0.5,
            "activation_fn": nn.Tanh,
            "ortho_init": False,
        }
    finally:
        env.close()


@pytest.mark.parametrize(
    ("training", "message"),
    [
        ({"policy_kwargs": []}, "training.policy_kwargs must be a mapping"),
        ({"policy_kwargs": None}, "training.policy_kwargs must be a mapping"),
        (
            {"policy_kwargs": {"activation_fn": "os.system"}},
            r"training.policy_kwargs.activation_fn",
        ),
        (
            {"log_std_init": -0.5, "policy_kwargs": {"log_std_init": -0.75}},
            r"training.log_std_init conflicts with training.policy_kwargs.log_std_init",
        ),
        (
            {"net_arch": [16, 8], "policy_kwargs": {"net_arch": [32]}},
            r"training.net_arch conflicts with training.policy_kwargs.net_arch",
        ),
    ],
)
def test_config_rejects_invalid_policy_kwargs(training, message):
    with pytest.raises(ValueError, match=message):
        validate_experiment_config(_config("PPO", **training))


def test_config_accepts_equivalent_ppo_shorthands():
    validate_experiment_config(
        _config(
            "PPO",
            net_arch=[16, 8],
            log_std_init=-0.5,
            policy_kwargs={"net_arch": [16, 8], "log_std_init": -0.5},
        )
    )
