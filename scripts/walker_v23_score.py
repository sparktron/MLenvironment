"""Score the frozen v23 evaluation under the registered rules.

The candidate is the v23 weak teacher (one push-teacher update per rollout).
The v22 control and v22 teacher are reported comparisons and form, with the
candidate, a three-point dose series. Rules are in
docs/walker_learning_history.md (2026-12-15, v23 pre-registration). The rule
functions are v22's, imported unchanged.
"""

import argparse
import gzip
import hashlib
import json
from pathlib import Path

from walker_v21_score import difference, summarize_course
from walker_v22_score import gate_verdict, judge, per_seed_scores
from walker_v23_evaluation import (
    CONDITIONS,
    COURSE,
    EPISODES,
    POLICIES,
    SEEDS,
    episode_base,
)

__all__ = ["gate_verdict", "load_records", "score"]

# v18 and both v22 arms are pinned to v22's committed manifest, whose own
# digest is registered here.
V22_MANIFEST = Path("docs/experiments/v22_teacher_obstacle_third/checkpoints.json")
V22_MANIFEST_SHA256 = "3b198751410d5a28fb4cae07960dc88ce3044b4844bf045b4de6139ebd1a8f7c"
PINNED = {"v18": "v18", "control": "control", "teacher": "teacher"}
CANDIDATE = "weak_teacher"
DOSE_SERIES = ("control", CANDIDATE, "teacher")  # 0, 1 and 4 updates per rollout


def registered_hashes(path=V22_MANIFEST):
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != V22_MANIFEST_SHA256:
        raise ValueError("The v22 checkpoint manifest differs from the registered one")
    return json.loads(data)


def check_manifest(manifest, registered):
    for seed in SEEDS:
        entry = manifest[str(seed)]
        if set(entry) != set(POLICIES):
            raise ValueError(f"seed {seed}: manifest policies differ")
        for policy, v22_name in PINNED.items():
            if entry[policy] != registered[str(seed)][v22_name]:
                raise ValueError(f"seed {seed}: {policy} is not the registered model")
        digests = [entry[policy]["checkpoint_sha256"] for policy in POLICIES]
        if len(set(digests)) != len(digests):
            raise ValueError(f"seed {seed}: two policies share a checkpoint")


def load_records(directory, registered=None):
    manifest = json.loads((directory / "checkpoints.json").read_text())
    check_manifest(manifest, registered_hashes() if registered is None else registered)
    records = {}
    for seed in SEEDS:
        records[seed] = {}
        layouts = None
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
                or entry["provenance"] != manifest[str(seed)][policy]
                or set(entry["conditions"]) != set(CONDITIONS)
            ):
                raise ValueError(f"{policy} seed {seed}: provenance mismatch")
            rows = {
                condition: entry["conditions"][condition]["rows"]
                for condition in CONDITIONS
            }
            for condition, episodes in rows.items():
                if [row["episode_seed"] for row in episodes] != expected_seeds:
                    raise ValueError(f"{policy} seed {seed}: {condition} seed mismatch")
            actual = [[box["bounds"] for box in row["boxes"]] for row in rows[COURSE]]
            if layouts is not None and layouts != actual:
                raise ValueError(f"{policy} seed {seed}: 3 cm course bounds differ")
            layouts = actual
            records[seed][policy] = rows
    return records


def score(records):
    per_seed = per_seed_scores(records)
    judged = {policy: judge(records, per_seed, policy) for policy in DOSE_SERIES}
    candidate = judged[CANDIDATE]
    pooled_course = {
        policy: summarize_course(
            [row for entry in records.values() for row in entry[policy][COURSE]]
        )
        for policy in POLICIES
    }
    return {
        "primary": {
            "course_wins": candidate["course_wins"],
            "verdict": candidate["obstacle_gate"],
        },
        "adopt_v23_weak_teacher": candidate["passes_all"],
        "weak_teacher": candidate,
        "reported": {
            "v22_control": judged["control"],
            "v22_teacher": judged["teacher"],
            "dose_series": {
                policy: {
                    cond: judged[policy]["v18_differences"][cond]
                    for cond in (COURSE, "push_180")
                }
                | {"mean_boxes_cleared": pooled_course[policy]["mean_boxes_cleared"]}
                for policy in DOSE_SERIES
            },
            "weak_teacher_minus_control": {
                cond: difference(records, cond, CANDIDATE, "control")
                for cond in CONDITIONS
            },
            "weak_teacher_minus_teacher": {
                cond: difference(records, cond, CANDIDATE, "teacher")
                for cond in CONDITIONS
            },
            "course_pooled": pooled_course,
        },
        "per_seed": per_seed,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, help="Defaults to <dir>/scores.json")
    args = parser.parse_args()
    result = score(load_records(args.dir))
    out = args.out or args.dir / "scores.json"
    out.write_text(json.dumps(result, indent=2) + "\n")
    print(
        json.dumps(
            {
                k: result[k]
                for k in ("primary", "adopt_v23_weak_teacher", "weak_teacher")
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
