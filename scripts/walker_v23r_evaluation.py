"""Evaluate v18, the v23 weak teacher or the v22 teacher for the push replication.

Registered in docs/walker_learning_history.md (2026-12-20, v23 push_strong
replication). It uses v23's checkpoints, normalizers and env configs
(`walker_v23_evaluation.SOURCES`) on a fresh episode block, 400 episodes per
seed, for the three push tests only. Unlike v23's evaluation, it runs on the
current env code. Each output records the commit it ran at, and a full run
refuses a working tree with uncommitted changes under `src/` or `scripts/`, so
every evaluation provably used one committed env.
"""

import argparse
import gzip
import json
import subprocess
from pathlib import Path

from stable_baselines3.common.utils import set_random_seed

from rl_framework.core.config.config import (
    DEFAULT_CONFIG_DIR,
    load_config,
    to_container,
)
from rl_framework.physics.locomotion.analysis import walker_diagnostics as wd
from walker_v14_evaluation import TERRAINS, transfer_rows, transfer_summary
from walker_v23_evaluation import PUSHES, SEEDS, SOURCES, checkpoint, hashes

EPISODES = 400
PRIMARY = "push_strong"
CONDITIONS = PUSHES
CANDIDATE = "weak_teacher"
REFERENCE = "v18"
POLICIES = (REFERENCE, CANDIDATE, "teacher")
ROOT = Path(__file__).resolve().parents[1]


def episode_base(seed):
    return 12_000_000 + 1000 * seed


def code_commit(require_clean=True):
    """The commit the evaluation runs at; optionally refuse local edits."""
    commit = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    if require_clean:
        dirty = subprocess.run(
            ["git", "status", "--porcelain", "--", "src", "scripts"],
            cwd=ROOT,
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
        if dirty:
            raise RuntimeError(f"Uncommitted changes under src/ or scripts/:\n{dirty}")
    return commit


def evaluate(policy, seed, episodes, first):
    cfg = to_container(load_config(SOURCES[policy][0], str(DEFAULT_CONFIG_DIR)))
    cfg["seed"] = cfg["environment"]["seed"] = seed
    cfg.setdefault("evaluation", {})["workers"] = 1
    path = checkpoint(policy, seed)
    provenance = hashes(path)
    model = wd._model_class(cfg).load(str(path), device="cpu")
    result = {}
    for condition in CONDITIONS:
        terrain = TERRAINS[condition]
        cfg["environment"]["terrain"] = terrain
        set_random_seed(first, using_cuda=False)
        env = wd._evaluation_env(cfg, path, 1)
        try:
            rows = transfer_rows(env, model, first, episodes, terrain)
        finally:
            env.close()
        result[condition] = {"rows": rows, "summary": transfer_summary(rows)}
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
    commit = code_commit(require_clean=not args.smoke)
    episodes = 2 if args.smoke else EPISODES
    first = episode_base(args.seed) + 500 if args.smoke else episode_base(args.seed)
    result = evaluate(args.policy, args.seed, episodes, first)
    if code_commit(require_clean=not args.smoke) != commit:
        raise RuntimeError("The checked-out commit changed during evaluation")
    result["code_commit"] = commit
    args.out.parent.mkdir(parents=True, exist_ok=True)
    temp = args.out.with_suffix(args.out.suffix + ".tmp")
    temp.write_bytes(
        gzip.compress(json.dumps(result, allow_nan=False).encode(), mtime=0)
    )
    temp.replace(args.out)


if __name__ == "__main__":
    main()
