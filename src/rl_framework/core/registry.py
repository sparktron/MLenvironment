"""Task registration and lazy plugin loading."""
from __future__ import annotations

import importlib
import os
from dataclasses import dataclass
from typing import Any, Callable

from rl_framework.plugins import PLUGIN_MODULES


@dataclass(frozen=True)
class TaskSpec:
    name: str
    make_env: Callable[..., Any]
    validate_config: Callable[..., Any] | None = None
    gui_schema: Callable[..., Any] | None = None
    build_train_vec_env: Callable[..., Any] | None = None
    build_eval_vec_env: Callable[..., Any] | None = None
    evaluate_rollouts: Callable[..., Any] | None = None
    # (env_cfg, training_cfg) -> env_cfg a trained policy is scored under, for
    # tasks whose training schedule moves env parameters away from the YAML.
    evaluation_env_config: Callable[..., Any] | None = None
    train_callbacks: Callable[..., Any] | None = None
    studies: Callable[..., Any] | None = None
    capabilities: frozenset[str] = frozenset()
    live_params: frozenset[str] = frozenset()


_tasks: dict[str, TaskSpec] = {}


def register_task(spec: TaskSpec) -> None:
    existing = _tasks.get(spec.name)
    if existing is not None and existing != spec:
        raise ValueError(f"Task {spec.name!r} is already registered")
    _tasks[spec.name] = spec


def load_plugins() -> None:
    extra = os.environ.get("RL_FRAMEWORK_PLUGINS", "")
    for module in (*PLUGIN_MODULES, *(name.strip() for name in extra.split(",") if name.strip())):
        importlib.import_module(module)


def registered_tasks() -> tuple[str, ...]:
    load_plugins()
    return tuple(sorted(_tasks))


def get_task(name: str) -> TaskSpec:
    load_plugins()
    try:
        return _tasks[name]
    except KeyError:
        raise ValueError(f"Unknown env_type={name}; registered tasks: {', '.join(sorted(_tasks))}") from None


def make_env(env_type: str, cfg: dict[str, Any]) -> Any:
    return get_task(env_type).make_env(cfg)


def evaluation_env_config(
    env_cfg: dict[str, Any], training_cfg: dict[str, Any] | None
) -> dict[str, Any]:
    """Return the env config a trained policy should be scored under."""
    hook = get_task(env_cfg["type"]).evaluation_env_config
    return env_cfg if hook is None else hook(env_cfg, training_cfg or {})
