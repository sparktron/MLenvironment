"""Evaluate one v21 checkpoint or its v18 baseline on the registered block."""

import argparse
import gzip
import json
from pathlib import Path

from stable_baselines3.common.utils import set_random_seed

from rl_framework.core.config.config import (
    DEFAULT_CONFIG_DIR,
    load_config,
    to_container,
)
from rl_framework.physics.locomotion.analysis import walker_diagnostics as wd
from walker_course_replay import COURSE, CourseTrace
from walker_swing_probe import probe_spec, run_probe, warm_up
from walker_train_obstacle_teacher import BASELINE, CONFIG
from walker_v14_evaluation import TERRAINS, transfer_rows, transfer_summary
from walker_v19_evaluation import _digest

SEEDS = range(21, 26)
EPISODES = 200
POLICIES = ("v18", "control", "teacher")
PUSHES = ("push_180", "push_strong", "push_timing")
TRANSFER = ("flat", "uneven", *PUSHES, COURSE)
CONDITIONS = (*TRANSFER, "forced_lift")


def checkpoint(policy, seed):
    name = BASELINE if policy == "v18" else f"{CONFIG}_{policy}"
    return Path("outputs") / name / f"seed_{seed}/checkpoints/final_model.zip"


def hashes(path):
    return {
        "checkpoint_sha256": _digest(path),
        "normalizer_sha256": _digest(path.with_name("final_model_vecnormalize.pkl")),
    }


def episode_base(seed):
    return 9_000_000 + 1000 * seed


def evaluate(policy, seed, episodes, first):
    config = BASELINE if policy == "v18" else CONFIG
    cfg = to_container(load_config(config, str(DEFAULT_CONFIG_DIR)))
    cfg["seed"] = cfg["environment"]["seed"] = seed
    cfg.setdefault("evaluation", {})["workers"] = 1
    path = checkpoint(policy, seed)
    provenance = hashes(path)
    model = wd._model_class(cfg).load(str(path), device="cpu")
    result = {}
    for condition in CONDITIONS:
        terrain = TERRAINS["flat" if condition == "forced_lift" else condition]
        cfg["environment"]["terrain"] = terrain
        set_random_seed(first, using_cuda=False)
        env = wd._evaluation_env(cfg, path, 1)
        try:
            trace = None
            if condition == COURSE:
                vec = env
                while hasattr(vec, "venv"):
                    vec = vec.venv
                trace = CourseTrace(vec.envs[0])
                vec.envs[0] = trace
            if condition == "forced_lift":
                warm_up(model, env, first)
                set_random_seed(first, using_cuda=False)
                rows = run_probe(model, env, first, episodes, probe_spec("trained"))
            else:
                rows = transfer_rows(env, model, first, episodes, terrain)
        finally:
            env.close()
        if trace is not None:
            rows = [
                {**row, **events}
                for row, events in zip(rows, trace.episodes, strict=True)
            ]
        result[condition] = {"rows": rows}
        if condition in TRANSFER:
            result[condition]["summary"] = transfer_summary(rows)
        print(f"{policy} seed {seed}: {condition} finished", flush=True)
    if provenance != hashes(path):
        raise RuntimeError("Checkpoint or normalizer changed during evaluation")
    return {
        "policy": policy,
        "seed": seed,
        "episode_seed_base": first,
        "episodes_per_condition": episodes,
        "provenance": provenance,
        "conditions": result,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", choices=SEEDS, type=int, required=True)
    parser.add_argument("--policy", choices=POLICIES, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--smoke", action="store_true", help="Two episodes off the registered block"
    )
    args = parser.parse_args()
    episodes = 2 if args.smoke else EPISODES
    first = episode_base(args.seed) + 500 if args.smoke else episode_base(args.seed)
    result = evaluate(args.policy, args.seed, episodes, first)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    temp = args.out.with_suffix(args.out.suffix + ".tmp")
    temp.write_bytes(
        gzip.compress(json.dumps(result, allow_nan=False).encode(), mtime=0)
    )
    temp.replace(args.out)


if __name__ == "__main__":
    main()
