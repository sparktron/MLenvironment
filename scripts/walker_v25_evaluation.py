"""Evaluate v23, v24 or v25 on one of the two registered v25 episode blocks.

Registered in docs/walker_learning_history.md (2026-12-25). Each run goes
through v24's `evaluate`, so conditions and protocol are v24's. The policy set,
the episode blocks and the episode count (400) differ. Each output records its
commit, and a full run refuses uncommitted changes under `src/` or `scripts/`.

`--manifest` hashes every checkpoint and normalizer once v25 training has
finished and writes the manifest the scorer verifies against.
"""

import argparse
import gzip
import json
from pathlib import Path

from walker_train_v25 import CONFIG as V25_CONFIG
from walker_train_v25 import EXPERIMENT as V25_EXPERIMENT
from walker_v23_evaluation import CONDITIONS, PUSHES, SEEDS, hashes
from walker_v23r_evaluation import code_commit
from walker_v24_evaluation import COURSE, episode_base, evaluate, output_name
from walker_v24_evaluation import SOURCES as V24_SOURCES

__all__ = ["CONDITIONS", "COURSE", "PUSHES", "SEEDS"]

EPISODES = 400  # per policy, seed, condition and block
BLOCKS = (15_000_000, 16_000_000)
# policy -> (config that builds the evaluation env, output experiment name)
SOURCES = {
    "v23": V24_SOURCES["v23"],
    "v24": V24_SOURCES["v24"],
    "v25": (V25_CONFIG, V25_EXPERIMENT),
}
POLICIES = tuple(SOURCES)


def checkpoint(policy, seed, outputs=Path("outputs")):
    return outputs / SOURCES[policy][1] / f"seed_{seed}/checkpoints/final_model.zip"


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
    result = evaluate(
        args.policy,
        args.seed,
        episodes,
        first,
        args.smoke_checkpoint or checkpoint(args.policy, args.seed),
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
