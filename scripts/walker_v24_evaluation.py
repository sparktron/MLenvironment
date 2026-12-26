"""Evaluate v18, v23 or v24 on one of the two registered v24 episode blocks.

Registered in docs/walker_learning_history.md (2026-12-22). Conditions and
protocol are v23's (`walker_v23_evaluation.py`, frozen at 678af16). The policy
set and episode blocks differ, and runs use the current env code. Each output
records its commit, and a full run refuses uncommitted changes under `src/` or
`scripts/`.

`--manifest` hashes every checkpoint and normalizer once v24 training has
finished and writes the manifest the scorer verifies against.
"""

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
from walker_train_v22 import CONFIG as V22_CONFIG
from walker_train_v24 import EXPERIMENT as V24_EXPERIMENT
from walker_v14_evaluation import TERRAINS, transfer_rows, transfer_summary
from walker_v23_evaluation import CONDITIONS, PUSHES, SEEDS, TRANSFER, hashes
from walker_v23_evaluation import SOURCES as V23_SOURCES
from walker_v23r_evaluation import code_commit

__all__ = ["CONDITIONS", "COURSE", "PUSHES", "SEEDS"]

EPISODES = 200  # per policy, seed, condition and block
BLOCKS = (13_000_000, 14_000_000)
# policy -> (config that builds the evaluation env, output experiment name)
SOURCES = {
    "v18": V23_SOURCES["v18"],
    "v23": V23_SOURCES["weak_teacher"],
    "v24": (V22_CONFIG, V24_EXPERIMENT),
}
POLICIES = tuple(SOURCES)


def checkpoint(policy, seed, outputs=Path("outputs")):
    return outputs / SOURCES[policy][1] / f"seed_{seed}/checkpoints/final_model.zip"


def episode_base(seed, block):
    return block + 1000 * seed


def output_name(seed, policy, block):
    return f"seed_{seed}_{policy}_{block // 1_000_000}M.json.gz"


def evaluate(policy, seed, episodes, first, path=None, config=None):
    config = SOURCES[policy][0] if config is None else config
    cfg = to_container(load_config(config, str(DEFAULT_CONFIG_DIR)))
    cfg["seed"] = cfg["environment"]["seed"] = seed
    cfg.setdefault("evaluation", {})["workers"] = 1
    path = checkpoint(policy, seed) if path is None else path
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


def write_manifest(out):
    if out.exists():
        raise FileExistsError(f"{out} already exists")
    manifest = {
        str(seed): {policy: hashes(checkpoint(policy, seed)) for policy in POLICIES}
        for seed in SEEDS
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(manifest, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, help="Write checkpoint hashes")
    parser.add_argument("--seed", choices=SEEDS, type=int)
    parser.add_argument("--policy", choices=POLICIES)
    parser.add_argument("--block", choices=BLOCKS, type=int)
    parser.add_argument("--out-dir", type=Path)
    parser.add_argument(
        "--smoke", action="store_true", help="Two episodes off the registered block"
    )
    parser.add_argument("--smoke-checkpoint", type=Path, help="Requires --smoke")
    args = parser.parse_args()
    if args.manifest is not None:
        write_manifest(args.manifest)
        return
    if None in (args.seed, args.policy, args.block, args.out_dir):
        parser.error(
            "--seed, --policy, --block and --out-dir are required unless --manifest"
        )
    if args.smoke_checkpoint is not None and not args.smoke:
        parser.error("--smoke-checkpoint requires --smoke")
    out = args.out_dir / output_name(args.seed, args.policy, args.block)
    if out.exists():
        raise FileExistsError(f"{out} already exists")
    commit = code_commit(require_clean=not args.smoke)
    episodes = 2 if args.smoke else EPISODES
    first = episode_base(args.seed, args.block) + (500 if args.smoke else 0)
    result = evaluate(args.policy, args.seed, episodes, first, args.smoke_checkpoint)
    if code_commit(require_clean=not args.smoke) != commit:
        raise RuntimeError("The checked-out commit changed during evaluation")
    result["code_commit"] = commit
    out.parent.mkdir(parents=True, exist_ok=True)
    temp = out.with_suffix(out.suffix + ".tmp")
    temp.write_bytes(
        gzip.compress(json.dumps(result, allow_nan=False).encode(), mtime=0)
    )
    temp.replace(out)


if __name__ == "__main__":
    main()
