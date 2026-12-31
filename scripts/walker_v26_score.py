"""Score the frozen v26 evaluation under the registered rules.

Registered in docs/walker_learning_history.md (2026-12-30). The candidate is
v26 and the reference is v25. The control is a comparison only.

- Primary, on 450 N survival (v26 - v25, paired). Refuted: 0-1 seeds win or the
  pooled difference is <= 0 (checked first). Holds: at least 3 seeds win, none
  loses and the pooled difference is at least +15 points. Otherwise
  inconclusive. A fall before the push counts as not surviving.
- Force credit, on 450 N survival (v26 - control): the pooled interval is
  entirely above 0 and at least 4 seeds have a positive difference. It does not
  affect adoption.
- Retention: v24's checks (`walker_v24_score.py`) against v25, plus boxes
  cleared, whose pooled lower bound must be at least -0.3.
- Adopt v26 only if the primary holds and every retention check passes.
"""

import argparse
import gzip
import json
from pathlib import Path

import numpy as np

import walker_v26_evaluation as protocol
from walker_train_v26 import registered_hashes
from walker_v19_score import paired_difference
from walker_v21_score import summarize_course
from walker_v22_score import per_seed_scores
from walker_v24_score import (
    box_difference,
    comparison,
    gate_verdict,
    merge,
    read_blocks,
    retention_checks,
)
from walker_v26_evaluation import BLOCKS, COURSE, POLICIES, SEEDS

CANDIDATE, CONTROL, REFERENCE = "v26", "v26_control", "v25"
MIN_POINTS = 15.0
MIN_POSITIVE_SEEDS = 4
MAX_BOX_LOSS = 0.3


def check_manifest(manifest, registered):
    for seed in SEEDS:
        entry = manifest[str(seed)]
        if set(entry) != set(POLICIES):
            raise ValueError(f"seed {seed}: manifest policies differ")
        if entry[REFERENCE] != registered[str(seed)][REFERENCE]:
            raise ValueError(f"seed {seed}: {REFERENCE} is not the registered model")
        digests = [entry[policy]["checkpoint_sha256"] for policy in POLICIES]
        if len(set(digests)) != len(digests):
            raise ValueError(f"seed {seed}: two policies share a checkpoint")


def read_survival(directory, manifest, commit):
    """Return {seed: {policy: rows}} for the 450 N episodes."""
    survival = {}
    for seed in SEEDS:
        survival[seed] = {}
        for policy in POLICIES:
            name = protocol.survival_name(seed, policy)
            with gzip.open(directory / name, "rt") as stream:
                entry = json.load(stream)
            if (
                entry["seed"] != seed
                or entry["policy"] != policy
                or entry["terrain"] != protocol.SURVIVAL_TERRAIN
                or entry["provenance"] != manifest[str(seed)][policy]
                or entry["code_commit"] != commit
            ):
                raise ValueError(f"{name}: provenance mismatch")
            if [r["seed"] for r in entry["rows"]] != list(protocol.SURVIVAL_SEEDS):
                raise ValueError(f"{name}: evaluation seed mismatch")
            survival[seed][policy] = entry["rows"]
    return survival


def load_records(directory, registered=None):
    """Return the blocks (as in v24), the 450 N rows and the commit."""
    manifest = json.loads((directory / "checkpoints.json").read_text())
    check_manifest(manifest, registered_hashes() if registered is None else registered)
    blocks, commit = read_blocks(directory, manifest, protocol)
    return blocks, read_survival(directory, manifest, commit), commit


def survived(rows):
    return np.array([r["push"]["survived_window"] is True for r in rows], dtype=float)


def survival_difference(survival, candidate, reference):
    """Paired differences in 450 N survival, in points: pooled and per seed."""
    diffs = {
        seed: survived(survival[seed][candidate]) - survived(survival[seed][reference])
        for seed in SEEDS
    }
    return {
        "pooled": paired_difference(list(diffs.values())),
        "per_seed": {seed: paired_difference([d]) for seed, d in diffs.items()},
    }


def survival_gate(survival):
    result = survival_difference(survival, CANDIDATE, REFERENCE)
    seeds = result["per_seed"]
    wins = [seed for seed, d in seeds.items() if d["ci95"][0] > 0]
    losses = [seed for seed, d in seeds.items() if d["ci95"][1] < 0]
    pooled = result["pooled"]["points"]
    return {
        "verdict": gate_verdict(wins, losses, pooled, minimum=MIN_POINTS),
        "seed_wins": wins,
        "seed_losses": losses,
        **result,
    }


def force_credit(survival):
    result = survival_difference(survival, CANDIDATE, CONTROL)
    positive = [seed for seed, d in result["per_seed"].items() if d["points"] > 0]
    return {
        "credited": result["pooled"]["ci95"][0] > 0
        and len(positive) >= MIN_POSITIVE_SEEDS,
        "positive_seeds": positive,
        **result,
    }


def decide(records, survival, per_seed):
    """Everything the registered decisions depend on, and nothing else."""
    primary = survival_gate(survival)
    retention = retention_checks(records, per_seed, CANDIDATE, REFERENCE)
    boxes = box_difference(records, CANDIDATE, REFERENCE)
    retention["boxes_cleared"] = {
        "passes": boxes["ci95"][0] >= -MAX_BOX_LOSS,
        "difference": boxes,
    }
    return {
        "primary": primary,
        "force_credit": force_credit(survival),
        "retention": retention,
        "adopt_v26": primary["verdict"] == "holds"
        and all(check["passes"] for check in retention.values()),
    }


def score(blocks, survival, commit=None):
    records = merge(blocks)
    per_seed = per_seed_scores(records)
    pairs = ((CANDIDATE, REFERENCE), (CANDIDATE, CONTROL), (CONTROL, REFERENCE))
    return {
        **decide(records, survival, per_seed),
        "code_commit": commit,
        "reported": {
            f"{a}_minus_{b}": {
                "survival_450N": survival_difference(survival, a, b),
                "both_blocks": comparison(records, a, b),
                "per_block": {k: comparison(blocks[k], a, b) for k in BLOCKS},
            }
            for a, b in pairs
        }
        | {
            "course_pooled": {
                policy: summarize_course(
                    [row for seed in SEEDS for row in records[seed][policy][COURSE]]
                )
                for policy in POLICIES
            },
            "survivors_450N": {
                seed: {
                    policy: {
                        "survived": int(survived(rows).sum()),
                        "fell_before_push": sum(
                            row["push"]["push_step"] is None for row in rows
                        ),
                        "episodes": len(rows),
                    }
                    for policy, rows in policies.items()
                }
                for seed, policies in survival.items()
            },
        },
        "per_seed": per_seed,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, help="Defaults to <dir>/scores.json")
    args = parser.parse_args()
    result = score(*load_records(args.dir))
    out = args.out or args.dir / "scores.json"
    out.write_text(json.dumps(result, indent=2) + "\n")
    decisions = ("primary", "force_credit", "retention", "adopt_v26")
    print(json.dumps({k: result[k] for k in decisions}, indent=2))


if __name__ == "__main__":
    main()
