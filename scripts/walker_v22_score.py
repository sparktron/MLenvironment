"""Score the frozen v22 evaluation under the registered rules.

The candidate is the v22 teacher arm. The v22 control and the v21 teacher are
reported comparisons. Rules are in docs/walker_learning_history.md
(2026-12-14, v22 pre-registration).
"""

import argparse
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np

from rl_framework.physics.locomotion.analysis.walker_diagnostics import wilson_interval
from walker_v21_score import difference, summarize_course
from walker_v22_evaluation import (
    CONDITIONS,
    COURSE,
    EPISODES,
    POLICIES,
    PUSHES,
    SEEDS,
    episode_base,
)

# v18 and v21-teacher hashes are pinned to v21's committed manifest, whose
# own digest is registered here.
V21_MANIFEST = Path("docs/experiments/v21_obstacle_matched_2026-12-13/checkpoints.json")
V21_MANIFEST_SHA256 = "9d62818791b99e395e3ae98711049ab2efb9e1fc2fb0ad17ff86f8a6418b381a"
PINNED = {"v18": "v18", "v21_teacher": "teacher"}
RETENTION = (*PUSHES, "uneven", "forced_lift")


def registered_hashes(path=V21_MANIFEST):
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != V21_MANIFEST_SHA256:
        raise ValueError("The v21 checkpoint manifest differs from the registered one")
    return json.loads(data)


def check_manifest(manifest, registered):
    for seed in SEEDS:
        entry = manifest[str(seed)]
        if set(entry) != set(POLICIES):
            raise ValueError(f"seed {seed}: manifest policies differ")
        for policy, v21_name in PINNED.items():
            if entry[policy] != registered[str(seed)][v21_name]:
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


def per_seed_scores(records):
    per_seed = {}
    for seed, policies in records.items():
        per_seed[seed] = {}
        for policy, conditions in policies.items():
            per_seed[seed][policy] = {}
            for condition, rows in conditions.items():
                falls = sum(row["fell"] for row in rows)
                entry = {
                    "falls": falls,
                    "ci95": list(wilson_interval(falls, len(rows))),
                }
                if condition == "flat":
                    entry["displacement"] = float(
                        np.mean([row["forward_displacement"] for row in rows])
                    )
                if condition == COURSE:
                    entry.update(summarize_course(rows))
                per_seed[seed][policy][condition] = entry
    return per_seed


def gate_verdict(wins):
    if wins >= 3:
        return "holds"
    if wins <= 1:
        return "refuted"
    return "inconclusive"


def judge(records, per_seed, policy):
    """Apply the registered gate and retention rules to one policy against v18."""
    pooled = {cond: difference(records, cond, policy, "v18") for cond in CONDITIONS}
    course_wins, flat_passes = [], []
    for seed, scores in per_seed.items():
        candidate, baseline = scores[policy], scores["v18"]
        if candidate[COURSE]["ci95"][1] < baseline[COURSE]["ci95"][0]:
            course_wins.append(seed)
        flat, ref = candidate["flat"], baseline["flat"]
        if (
            100 * (flat["falls"] - ref["falls"]) / EPISODES <= 10
            and flat["displacement"] >= 0.9 * ref["displacement"]
        ):
            flat_passes.append(seed)
    retention = {
        "flat": {"passes": len(flat_passes) >= 4, "passing_seeds": flat_passes}
    }
    for condition in RETENTION:
        clearly_regressed = [
            seed
            for seed, scores in per_seed.items()
            if scores[policy][condition]["ci95"][0]
            > scores["v18"][condition]["ci95"][1]
        ]
        retention[condition] = {
            "passes": pooled[condition]["ci95"][1] <= 5 and not clearly_regressed,
            "clearly_regressed": clearly_regressed,
        }
    verdict = gate_verdict(len(course_wins))
    return {
        "v18_differences": pooled,
        "course_wins": course_wins,
        "obstacle_gate": verdict,
        "retention": retention,
        "passes_all": verdict == "holds"
        and all(r["passes"] for r in retention.values()),
    }


def score(records):
    per_seed = per_seed_scores(records)
    teacher = judge(records, per_seed, "teacher")
    control = judge(records, per_seed, "control")
    pooled_course = {
        policy: summarize_course(
            [row for entry in records.values() for row in entry[policy][COURSE]]
        )
        for policy in POLICIES
    }
    return {
        "primary": {
            "course_wins": teacher["course_wins"],
            "verdict": teacher["obstacle_gate"],
        },
        "adopt_v22_teacher": teacher["passes_all"],
        "teacher": teacher,
        "reported": {
            "control": control,
            "control_would_pass_all": control["passes_all"],
            "teacher_minus_control": {
                cond: difference(records, cond, "teacher", "control")
                for cond in ("push_180", COURSE)
            },
            "teacher_minus_v21_teacher": {
                cond: difference(records, cond, "teacher", "v21_teacher")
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
            {k: result[k] for k in ("primary", "adopt_v22_teacher", "teacher")},
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
