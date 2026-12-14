"""Score the frozen v21 evaluation against the matched control and v18."""

import argparse
import gzip
import json
from collections import Counter
from pathlib import Path

import numpy as np

from rl_framework.physics.locomotion.analysis.walker_diagnostics import wilson_interval
from walker_v19_score import paired_difference
from walker_v21_evaluation import (
    CONDITIONS,
    COURSE,
    EPISODES,
    POLICIES,
    PUSHES,
    SEEDS,
    episode_base,
)


def load_records(directory):
    manifest = json.loads((directory / "checkpoints.json").read_text())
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


def difference(records, condition, candidate, reference):
    return paired_difference(
        [
            np.array([row["fell"] for row in rows[candidate][condition]], dtype=float)
            - np.array([row["fell"] for row in rows[reference][condition]], dtype=float)
            for rows in records.values()
        ]
    )


def summarize_course(rows):
    boxes = [Counter() for _ in range(max(len(row["boxes"]) for row in rows))]
    failures = Counter()
    for row in rows:
        last_reached = None
        for index, box in enumerate(row["boxes"]):
            if box["reached"] is not None:
                boxes[index]["reached"] += 1
                last_reached = index
            if box["cleared"] is not None:
                boxes[index]["cleared"] += 1
                if not box["overlap"]:
                    boxes[index]["cleared_without_overlap"] += 1
        if not row["fell"]:
            failures["time_limit"] += 1
        elif last_reached is None:
            failures["before_first_box"] += 1
        elif row["boxes"][last_reached]["cleared"] is None:
            failures["before_clear"] += 1
            boxes[last_reached]["fell_before_clear"] += 1
            if {"toe_entry", "foot_entry"} & row["boxes"][last_reached][
                "contacts"
            ].keys():
                boxes[last_reached]["fell_before_clear_with_front_contact"] += 1
        else:
            failures["between_boxes"] += 1
            boxes[last_reached]["fell_between_boxes"] += 1
    return {
        "mean_boxes_cleared": sum(box["cleared"] for box in boxes) / len(rows),
        "mean_displacement": float(
            np.mean([row["forward_displacement"] for row in rows])
        ),
        "terminal_locations": dict(failures),
        "boxes": [dict(box) for box in boxes],
    }


def score(records):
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

    candidates = {}
    for policy in ("control", "teacher"):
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
        for condition in (*PUSHES, "uneven", "forced_lift"):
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
        candidates[policy] = {
            "v18_differences": pooled,
            "course_wins": course_wins,
            "course_passes": len(course_wins) >= 3,
            "retention": retention,
            "adopt": len(course_wins) >= 3
            and all(r["passes"] for r in retention.values()),
        }
    effect = difference(records, "push_180", "teacher", "control")
    push_retained = all(
        candidates["teacher"]["retention"][cond]["passes"] for cond in PUSHES
    )
    low, high = effect["ci95"]
    if low >= 0 or not push_retained:
        verdict = "refuted"
    elif high < 0:
        verdict = "holds"
    else:
        verdict = "inconclusive"
    return {
        "teacher_effect": {
            **effect,
            "push_retained": push_retained,
            "verdict": verdict,
        },
        "candidates": candidates,
        "course_pooled": {
            policy: summarize_course(
                [r for entry in records.values() for r in entry[policy][COURSE]]
            )
            for policy in POLICIES
        },
        "per_seed": per_seed,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dir", type=Path, required=True)
    args = parser.parse_args()
    result = score(load_records(args.dir))
    (args.dir / "scores.json").write_text(json.dumps(result, indent=2) + "\n")
    print(
        json.dumps({k: result[k] for k in ("teacher_effect", "candidates")}, indent=2)
    )


if __name__ == "__main__":
    main()
