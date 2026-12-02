from rl_framework.core.registry import TaskSpec, register_task
from rl_framework.physics.locomotion.gui_schema import gui_schema
from rl_framework.physics.locomotion.validation import validate_config
from rl_framework.physics.locomotion.walker_bullet import LIVE_PARAMS, WalkerBulletEnv

def _train_callbacks(cfg, paths, slot):
    from .training import train_callbacks
    return train_callbacks(cfg, paths, slot)


def _evaluation_env_config(env_cfg, training_cfg):
    from .perturbations import without_training_perturbations
    from .velocity_target_ramp_callback import ramp_end_env_config
    return without_training_perturbations(ramp_end_env_config(env_cfg, training_cfg))


def _studies():
    from .analysis.quality_study import study_specs
    return study_specs()


register_task(TaskSpec(
    studies=_studies, name="walker_bullet", make_env=WalkerBulletEnv, validate_config=validate_config, gui_schema=gui_schema,
    train_callbacks=_train_callbacks,
    evaluation_env_config=_evaluation_env_config,
    live_params=LIVE_PARAMS,
    capabilities=frozenset({"off_policy", "best_model_eval", "velocity_target_ramp"}),
))

__all__ = ["WalkerBulletEnv"]
