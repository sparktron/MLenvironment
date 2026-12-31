"""Score the frozen v24 evaluation under the registered rules.

Registered in docs/walker_learning_history.md (2026-12-22). The candidate is
v24 and the reference is v23. Both episode blocks are scored together.

- Course gate, on boxes cleared (v24 - v23, paired). Refuted: 0-1 seeds win or
  the pooled difference is <= 0 (checked first). Holds: at least 3 seeds win,
  none loses, the pooled difference is at least +0.3 boxes and it is above 0
  in each block. Otherwise inconclusive.
- Retention, on falls: the pooled upper bound is at most +5 points and no
  seed's Wilson interval is entirely above v23's. Flat has its own rule.
- Adopt v24 only if the gate holds and every retention check passes.
"""

import argparse
import gzip
import json
from pathlib import Path

import numpy as np

import walker_v24_evaluation as v24_protocol
from walker_v19_score import paired_difference
from walker_v21_score import difference, summarize_course
from walker_v22_score import per_seed_scores
from walker_v23r_score import registered_hashes
from walker_v24_evaluation import (
    BLOCKS,
    CONDITIONS,
    COURSE,
    POLICIES,
    PUSHES,
    SEEDS,
)

CANDIDATE = "v24"
REFERENCE = "v23"
PINNED = {"v18": "v18", "v23": "weak_teacher"}  # names in v23's manifest
RETENTION = (*PUSHES, "uneven", "forced_lift", COURSE)
MIN_SEED_WINS = 3
MIN_BOXES = 0.3
MAX_FALL_INCREASE = 5.0


def check_manifest(manifest, registered):
    for seed in SEEDS:
        entry = manifest[str(seed)]
        if set(entry) != set(POLICIES):
            raise ValueError(f"seed {seed}: manifest policies differ")
        for policy, v23_name in PINNED.items():
            if entry[policy] != registered[str(seed)][v23_name]:
                raise ValueError(f"seed {seed}: {policy} is not the registered model")
        digests = [entry[policy]["checkpoint_sha256"] for policy in POLICIES]
        if len(set(digests)) != len(digests):
            raise ValueError(f"seed {seed}: two policies share a checkpoint")


def load_records(directory, registered=None):
    """Return {block: {seed: {policy: {condition: rows}}}} and the commit."""
    manifest = json.loads((directory / "checkpoints.json").read_text())
    check_manifest(manifest, registered_hashes() if registered is None else registered)
    return read_blocks(directory, manifest, v24_protocol)


def read_blocks(directory, manifest, protocol):
    """Load and check every record of `protocol`, an evaluator module."""
    blocks, commits = {}, set()
    for block in protocol.BLOCKS:
        blocks[block] = {}
        for seed in SEEDS:
            blocks[block][seed] = {}
            layouts = None
            first = protocol.episode_base(seed, block)
            expected_seeds = list(range(first, first + protocol.EPISODES))
            for policy in protocol.POLICIES:
                name = protocol.output_name(seed, policy, block)
                with gzip.open(directory / name, "rt") as stream:
                    entry = json.load(stream)
                if (
                    entry["seed"] != seed
                    or entry["policy"] != policy
                    or entry["episodes_per_condition"] != protocol.EPISODES
                    or entry["episode_seed_base"] != first
                    or entry["provenance"] != manifest[str(seed)][policy]
                    or set(entry["conditions"]) != set(CONDITIONS)
                ):
                    raise ValueError(f"{name}: provenance mismatch")
                commits.add(entry["code_commit"])
                rows = {c: entry["conditions"][c]["rows"] for c in CONDITIONS}
                for condition, episodes in rows.items():
                    if [row["episode_seed"] for row in episodes] != expected_seeds:
                        raise ValueError(f"{name}: {condition} seed mismatch")
                actual = [[b["bounds"] for b in row["boxes"]] for row in rows[COURSE]]
                if layouts is not None and layouts != actual:
                    raise ValueError(f"{name}: 3 cm course bounds differ")
                layouts = actual
                blocks[block][seed][policy] = rows
    if len(commits) != 1:
        raise ValueError(f"Evaluations ran at different commits: {sorted(commits)}")
    return blocks, commits.pop()


def merge(blocks):
    """Join the blocks' episodes within each seed, policy and condition."""
    return {
        seed: {
            policy: {
                cond: [
                    r for block in blocks.values() for r in block[seed][policy][cond]
                ]
                for cond in CONDITIONS
            }
            for policy in next(iter(blocks.values()))[seed]
        }
        for seed in SEEDS
    }


def boxes_cleared(rows):
    return np.array(
        [sum(box["cleared"] is not None for box in row["boxes"]) for row in rows],
        dtype=float,
    )


def box_difference(records, candidate, reference, seeds=SEEDS):
    """Paired difference in mean boxes cleared, with the usual bootstrap."""
    result = paired_difference(
        [
            boxes_cleared(records[seed][candidate][COURSE])
            - boxes_cleared(records[seed][reference][COURSE])
            for seed in seeds
        ]
    )
    # paired_difference reports percentage points; boxes are plain counts.
    return {
        "boxes": result["points"] / 100,
        "ci95": [bound / 100 for bound in result["ci95"]],
    }


def gate_verdict(wins, losses, pooled, by_block=(), minimum=MIN_BOXES):
    if len(wins) <= 1 or pooled <= 0:
        return "refuted"
    if (
        len(wins) >= MIN_SEED_WINS
        and not losses
        and pooled >= minimum
        and all(value > 0 for value in by_block)
    ):
        return "holds"
    return "inconclusive"


def course_gate(blocks, records, candidate=CANDIDATE):
    seeds = {s: box_difference(records, candidate, REFERENCE, [s]) for s in SEEDS}
    wins = [seed for seed, d in seeds.items() if d["ci95"][0] > 0]
    losses = [seed for seed, d in seeds.items() if d["ci95"][1] < 0]
    pooled = box_difference(records, candidate, REFERENCE)
    by_block = {b: box_difference(blocks[b], candidate, REFERENCE) for b in blocks}
    return {
        "verdict": gate_verdict(
            wins, losses, pooled["boxes"], [d["boxes"] for d in by_block.values()]
        ),
        "seed_wins": wins,
        "seed_losses": losses,
        "pooled": pooled,
        "per_block": by_block,
        "per_seed": seeds,
    }


def retention_checks(records, per_seed, candidate=CANDIDATE, reference=REFERENCE):
    flat_passes = []
    for seed, scores in per_seed.items():
        flat, ref = scores[candidate]["flat"], scores[reference]["flat"]
        episodes = len(records[seed][candidate]["flat"])
        if (
            100 * (flat["falls"] - ref["falls"]) / episodes <= 10
            and flat["displacement"] >= 0.9 * ref["displacement"]
        ):
            flat_passes.append(seed)
    checks = {"flat": {"passes": len(flat_passes) >= 4, "passing_seeds": flat_passes}}
    for condition in RETENTION:
        pooled = difference(records, condition, candidate, reference)
        regressed = [
            seed
            for seed, scores in per_seed.items()
            if scores[candidate][condition]["ci95"][0]
            > scores[reference][condition]["ci95"][1]
        ]
        checks[condition] = {
            "passes": pooled["ci95"][1] <= MAX_FALL_INCREASE and not regressed,
            "difference": pooled,
            "clearly_regressed": regressed,
        }
    return checks


def comparison(records, candidate, reference):
    return {
        "falls": {c: difference(records, c, candidate, reference) for c in CONDITIONS},
        "boxes_cleared": box_difference(records, candidate, reference),
    }


def decide(blocks, records, per_seed):
    """Everything the registered decision depends on, and nothing else."""
    primary = course_gate(blocks, records)
    retention = retention_checks(records, per_seed)
    return {
        "primary": primary,
        "retention": retention,
        "adopt_v24": primary["verdict"] == "holds"
        and all(check["passes"] for check in retention.values()),
    }


def score(blocks, commit=None):
    records = merge(blocks)
    per_seed = per_seed_scores(records)
    pairs = (("v24", "v23"), ("v24", "v18"), ("v23", "v18"))
    return {
        **decide(blocks, records, per_seed),
        "code_commit": commit,
        "reported": {
            f"{a}_minus_{b}": {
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
            }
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
    print(
        json.dumps(
            {k: result[k] for k in ("primary", "retention", "adopt_v24")}, indent=2
        )
    )


if __name__ == "__main__":
    main()
