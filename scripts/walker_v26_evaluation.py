"""Evaluate v25, the v26 control or v26 on the registered v26 episodes.

Registered in docs/walker_learning_history.md (2026-12-30). Two kinds of run:

- `--survival`: the primary. Phase 3's `push_strong` case (one 450 N push after
  400 steps, deterministic) on evaluation seeds 40001-40200.
- `--block`: v25's conditions and protocol on one of two fresh episode blocks,
  through v24's `evaluate`.

Each output records its commit, and a full run refuses uncommitted changes under
`src/` or `scripts/`. `--manifest` hashes every checkpoint and normalizer once
v26 training has finished and writes the manifest the scorer verifies against.
"""

import argparse
import gzip
import json
from copy import deepcopy
from pathlib import Path

import numpy as np

from phase3_robustness import (
    EPISODE_STEPS,
    FOLLOWUP_TERRAINS,
    _force_steps,
    _walker_episode,
)
from rl_framework.core.config.config import (
    DEFAULT_CONFIG_DIR,
    load_config,
    to_container,
)
from rl_framework.physics.locomotion.analysis import walker_diagnostics as wd
from rl_framework.physics.locomotion.config import SimConfig
from walker_train_v26 import ARMS
from walker_v23_evaluation import CONDITIONS, PUSHES, SEEDS, hashes
from walker_v23r_evaluation import code_commit
from walker_v24_evaluation import COURSE, episode_base, evaluate, output_name
from walker_v25_evaluation import SOURCES as V25_SOURCES

__all__ = ["CONDITIONS", "COURSE", "PUSHES", "SEEDS"]

EPISODES = 400  # per policy, seed, condition and block
BLOCKS = (17_000_000, 18_000_000)
SURVIVAL_SEEDS = tuple(range(40_001, 40_201))
SURVIVAL_SMOKE_SEEDS = (40_501, 40_502)
SURVIVAL_TERRAIN = FOLLOWUP_TERRAINS["push_strong"]
# policy -> (config that builds the evaluation env, output experiment name)
SOURCES = {
    "v25": V25_SOURCES["v25"],
    "v26_control": (ARMS["control"], ARMS["control"]),
    "v26": (ARMS["strong"], ARMS["strong"]),
}
POLICIES = tuple(SOURCES)


def checkpoint(policy, seed, outputs=Path("outputs")):
    return outputs / SOURCES[policy][1] / f"seed_{seed}/checkpoints/final_model.zip"


def survival_name(seed, policy):
    return f"seed_{seed}_{policy}_450N.json.gz"


def evaluate_survival(policy, seed, episode_seeds, path):
    """Phase 3's `push_strong` episodes, without its paired flat runs."""
    cfg = to_container(load_config(SOURCES[policy][0], str(DEFAULT_CONFIG_DIR)))
    cfg.setdefault("evaluation", {})["workers"] = 1
    cfg["environment"]["termination"]["max_steps"] = EPISODE_STEPS
    cfg["environment"]["terrain"] = deepcopy(SURVIVAL_TERRAIN)
    force_steps = _force_steps(
        SURVIVAL_TERRAIN, SimConfig.from_dict(deepcopy(cfg["environment"]["sim"]))
    )
    provenance = hashes(path)
    model = wd._model_class(cfg).load(str(path), device="cpu")

    def predict(obs, step):
        return np.asarray(model.predict(obs, deterministic=True)[0])

    env = wd._evaluation_env(cfg, path, 1)
    try:
        rows = [_walker_episode(env, predict, s, force_steps) for s in episode_seeds]
    finally:
        env.close()
    if provenance != hashes(path):
        raise RuntimeError("Checkpoint or normalizer changed during evaluation")
    return {
        "policy": policy,
        "seed": seed,
        "terrain": SURVIVAL_TERRAIN,
        "provenance": provenance,
        "rows": rows,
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
    kind = parser.add_mutually_exclusive_group(required=True)
    kind.add_argument("--manifest", type=Path, help="Write checkpoint hashes")
    kind.add_argument("--survival", action="store_true", help="450 N survival")
    kind.add_argument("--block", choices=BLOCKS, type=int)
    parser.add_argument("--seed", choices=SEEDS, type=int)
    parser.add_argument("--policy", choices=POLICIES)
    parser.add_argument("--out-dir", type=Path)
    parser.add_argument(
        "--smoke", action="store_true", help="Two episodes off the registered ones"
    )
    parser.add_argument("--smoke-checkpoint", type=Path, help="Requires --smoke")
    args = parser.parse_args()
    if args.manifest is not None:
        write_manifest(args.manifest)
        return
    if None in (args.seed, args.policy, args.out_dir):
        parser.error("--seed, --policy and --out-dir are required unless --manifest")
    if args.smoke_checkpoint is not None and not args.smoke:
        parser.error("--smoke-checkpoint requires --smoke")
    out = args.out_dir / (
        survival_name(args.seed, args.policy)
        if args.survival
        else output_name(args.seed, args.policy, args.block)
    )
    if out.exists():
        raise FileExistsError(f"{out} already exists")
    commit = code_commit(require_clean=not args.smoke)
    path = args.smoke_checkpoint or checkpoint(args.policy, args.seed)
    if args.survival:
        episode_seeds = SURVIVAL_SMOKE_SEEDS if args.smoke else SURVIVAL_SEEDS
        result = evaluate_survival(args.policy, args.seed, episode_seeds, path)
    else:
        episodes = 2 if args.smoke else EPISODES
        first = episode_base(args.seed, args.block) + (500 if args.smoke else 0)
        result = evaluate(
            args.policy,
            args.seed,
            episodes,
            first,
            path,
            config=SOURCES[args.policy][0],
        )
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
