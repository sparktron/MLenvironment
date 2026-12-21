"""Score the v23 push_strong replication under the registered rule.

Registered in docs/walker_learning_history.md (2026-12-20). H-strong: v23 (the
weak teacher) falls less than v18 under 240 N pushes on a fresh episode block.

- holds: pooled paired difference v23 - v18 has upper 95% CI < 0 and v23 has
  fewer falls than v18 in at least 4 of 5 seeds;
- refuted: the point estimate is >= 0 or the upper CI is >= +2 points;
- inconclusive: anything else.

Checkpoints are pinned to v23's committed manifest, whose digest is
registered here. Every evaluation must have run at the same commit.
"""

import argparse
import gzip
import hashlib
import json
from pathlib import Path

from walker_v21_score import difference
from walker_v22_score import per_seed_scores
from walker_v23r_evaluation import (
    CANDIDATE,
    CONDITIONS,
    EPISODES,
    POLICIES,
    PRIMARY,
    REFERENCE,
    SEEDS,
    episode_base,
)

V23_MANIFEST = Path("docs/experiments/v23_weak_teacher/checkpoints.json")
V23_MANIFEST_SHA256 = "c3b749f80c25045643d2d98def6fd1b96ebbd52543acd9eaad318a59fb742fac"
ORIGINAL_POINTS = -11.0  # v23 - v18 on push_strong, v23 evaluation (unregistered)
MIN_SEED_WINS = 4
REFUTE_UPPER = 2.0


def registered_hashes(path=V23_MANIFEST):
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != V23_MANIFEST_SHA256:
        raise ValueError("The v23 checkpoint manifest differs from the registered one")
    return json.loads(data)


def load_records(directory, registered=None):
    registered = registered_hashes() if registered is None else registered
    records, commits = {}, set()
    for seed in SEEDS:
        records[seed] = {}
        first = episode_base(seed)
        expected_seeds = list(range(first, first + EPISODES))
        for policy in POLICIES:
            with gzip.open(directory / f"seed_{seed}_{policy}.json.gz", "rt") as stream:
                entry = json.load(stream)
            if (
                entry["seed"] != seed
                or entry["policy"] != policy
                or entry["episodes_per_condition"] != EPISODES
                or entry["episode_seed_base"] != first
                or entry["provenance"] != registered[str(seed)][policy]
                or set(entry["conditions"]) != set(CONDITIONS)
            ):
                raise ValueError(f"{policy} seed {seed}: provenance mismatch")
            commits.add(entry["code_commit"])
            rows = {c: entry["conditions"][c]["rows"] for c in CONDITIONS}
            for condition, episodes in rows.items():
                if [row["episode_seed"] for row in episodes] != expected_seeds:
                    raise ValueError(f"{policy} seed {seed}: {condition} seed mismatch")
            records[seed][policy] = rows
    if len(commits) != 1:
        raise ValueError(f"Evaluations ran at different commits: {sorted(commits)}")
    return records, commits.pop()


def verdict(pooled, seed_wins):
    upper = pooled["ci95"][1]
    if pooled["points"] >= 0 or upper >= REFUTE_UPPER:
        return "refuted"
    if upper < 0 and len(seed_wins) >= MIN_SEED_WINS:
        return "holds"
    return "inconclusive"


def score(records, commit=None):
    per_seed = per_seed_scores(records)
    seed_wins = [
        seed
        for seed in SEEDS
        if per_seed[seed][CANDIDATE][PRIMARY]["falls"]
        < per_seed[seed][REFERENCE][PRIMARY]["falls"]
    ]
    pooled = difference(records, PRIMARY, CANDIDATE, REFERENCE)
    return {
        "primary": {
            "condition": PRIMARY,
            "difference": pooled,
            "seed_wins": seed_wins,
            "verdict": verdict(pooled, seed_wins),
        },
        "code_commit": commit,
        "reported": {
            "ratio_to_original": pooled["points"] / ORIGINAL_POINTS,
            "weak_teacher_minus_v18": {
                c: difference(records, c, CANDIDATE, REFERENCE) for c in CONDITIONS
            },
            "teacher_minus_v18": {
                c: difference(records, c, "teacher", REFERENCE) for c in CONDITIONS
            },
            "weak_teacher_minus_teacher": {
                c: difference(records, c, CANDIDATE, "teacher") for c in CONDITIONS
            },
        },
        "per_seed": per_seed,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, help="Defaults to <dir>/scores.json")
    args = parser.parse_args()
    records, commit = load_records(args.dir)
    result = score(records, commit)
    out = args.out or args.dir / "scores.json"
    out.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({"primary": result["primary"], "code_commit": commit}, indent=2))


if __name__ == "__main__":
    main()
