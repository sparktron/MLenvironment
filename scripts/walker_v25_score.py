"""Score the frozen v25 evaluation under the registered rules.

Registered in docs/walker_learning_history.md (2026-12-25). The candidate is
v25 and the reference is v23. The course gate and the retention checks are
v24's, applied by the same functions (`walker_v24_score.py`).

- Mix credit, on boxes cleared (v25 - v24, paired): the pooled interval is
  entirely above 0 and at least 4 seeds have a positive difference. It does not
  affect adoption.
- Adopt v25 only if the course gate holds and every retention check passes.
"""

import argparse
import hashlib
import json
from pathlib import Path

import walker_v25_evaluation as protocol
from walker_v21_score import summarize_course
from walker_v22_score import per_seed_scores
from walker_v24_score import (
    box_difference,
    comparison,
    course_gate,
    merge,
    read_blocks,
    retention_checks,
)
from walker_v25_evaluation import BLOCKS, COURSE, POLICIES, SEEDS

CANDIDATE = "v25"
MIX_REFERENCE = "v24"
V24_MANIFEST = Path("docs/experiments/v24_weak_teacher_continuation/checkpoints.json")
V24_MANIFEST_SHA256 = "027f8e272e9e49d5ff3181f265dbd1d073151e8c071e1ece0aebc4ff58a2b35c"
MIN_POSITIVE_SEEDS = 4


def registered_hashes(path=V24_MANIFEST):
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != V24_MANIFEST_SHA256:
        raise ValueError("The v24 checkpoint manifest differs from the registered one")
    return json.loads(data)


def check_manifest(manifest, registered):
    for seed in SEEDS:
        entry = manifest[str(seed)]
        if set(entry) != set(POLICIES):
            raise ValueError(f"seed {seed}: manifest policies differ")
        for policy in ("v23", "v24"):
            if entry[policy] != registered[str(seed)][policy]:
                raise ValueError(f"seed {seed}: {policy} is not the registered model")
        digests = [entry[policy]["checkpoint_sha256"] for policy in POLICIES]
        if len(set(digests)) != len(digests):
            raise ValueError(f"seed {seed}: two policies share a checkpoint")


def load_records(directory, registered=None):
    """Return {block: {seed: {policy: {condition: rows}}}} and the commit."""
    manifest = json.loads((directory / "checkpoints.json").read_text())
    check_manifest(manifest, registered_hashes() if registered is None else registered)
    return read_blocks(directory, manifest, protocol)


def mix_credit(records):
    pooled = box_difference(records, CANDIDATE, MIX_REFERENCE)
    seeds = {s: box_difference(records, CANDIDATE, MIX_REFERENCE, [s]) for s in SEEDS}
    positive = [seed for seed, d in seeds.items() if d["boxes"] > 0]
    return {
        "credited": pooled["ci95"][0] > 0 and len(positive) >= MIN_POSITIVE_SEEDS,
        "positive_seeds": positive,
        "pooled": pooled,
        "per_seed": seeds,
    }


def decide(blocks, records, per_seed):
    """Everything the registered decisions depend on, and nothing else."""
    primary = course_gate(blocks, records, CANDIDATE)
    retention = retention_checks(records, per_seed, CANDIDATE)
    return {
        "primary": primary,
        "mix_credit": mix_credit(records),
        "retention": retention,
        "adopt_v25": primary["verdict"] == "holds"
        and all(check["passes"] for check in retention.values()),
    }


def score(blocks, commit=None):
    records = merge(blocks)
    per_seed = per_seed_scores(records)
    pairs = (("v25", "v23"), ("v25", "v24"), ("v24", "v23"))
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
    decisions = ("primary", "mix_credit", "retention", "adopt_v25")
    print(json.dumps({k: result[k] for k in decisions}, indent=2))


if __name__ == "__main__":
    main()
