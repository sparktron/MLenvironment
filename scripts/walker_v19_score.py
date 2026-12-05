"""Score the registered v19 obstacle test (v19 vs frozen v18).

Rules are the 2026-12-05 v19 pre-registration in
docs/walker_learning_history.md. Readings that the registration leaves open
were fixed in the freeze addendum before either policy was evaluated on the
registered block; they are marked "(addendum)" below.

1. Primary (single 3 cm box). A success requires the registered v14 crossing
   (both foot bounding boxes and the torso beyond the far edge, x = 1.30 m, at
   the same control step) followed by 60 control steps without a fall.
   (addendum) Every episode counts in the denominator: a fall before the box
   or a stall is a failure, and a crossing censored by the time limit before
   60 steps is a failure (counted and reported). A seed is a win when v19's
   95% Wilson success interval lies entirely above v18's. 4-5 wins holds,
   0-1 refuted, otherwise inconclusive.
2. Repeated course. v19's Wilson fall interval on the randomized-spacing
   3 cm course (``obstacles_3cm``) lies entirely below v18's in at least 3/5
   seeds.
3. Retention, all must pass:
   a. Flat: in at least 4/5 seeds, (addendum) the same seed has both v19
      falls at most 10 points above v18 and v19 displacement at least 90% of
      v18's.
   b. push_180, push_strong, push_timing, uneven and forced lift (dose 0.4):
      the pooled paired v19 - v18 fall difference has a 95% interval upper end
      of at most +5 points, and (addendum) in no seed does v19's Wilson fall
      interval on that condition lie entirely above v18's.
4. Adopt v19 only if the primary holds, the repeated course passes and every
   retention check passes. If the primary holds and the repeated course
   fails, inspect repeated exposure before revising the policy.

Reported, not scored: the reverse pulse (dose 0.2), per-seed and pooled; the
single-box outcome classes, first loaded contact types, post-crossing falls
and success difference; course distance on obstacles_3cm; the other courses.

Pooled intervals: 2000 bootstrap draws, rng seed 0, resampling paired
episodes within seed. Input is ``v19_seed_<s>.json.gz`` from
walker_v19_evaluation.py with default arguments. The scorer refuses to score
unless episode seeds, counts and parts match the registration, v18's
checkpoints are the adopted ones, every box replay is approach-matched and,
where ``outputs/`` holds the v19 checkpoints, they match the records.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np
from walker_swing_probe_score import REGISTERED_CHECKPOINTS as _EARLIER
from walker_v16_score import SEEDS, _load_json, below, verdict

from rl_framework.core.training.statistics import wilson_interval

CONTROL, CANDIDATE = "v18", "v19"
POLICIES = (CONTROL, CANDIDATE)
CONFIG_NAMES = {
    "v18": "walker_reward_v18_swing_perturbation_continuation",
    "v19": "walker_reward_v19_obstacle_continuation",
}
EPISODES = 200
PARTS = ("transfer", "box", "reverse")
COURSE = "obstacles_3cm"
REPEATED_COURSE_WINS = 3
NONINFERIORITY_POINTS = 5.0
FLAT_FALL_POINTS = 10.0
FLAT_DISPLACEMENT_FRACTION = 0.9
FORCED_LIFT_DOSE = "0.4"
RETENTION_POOLED = ("push_180", "push_strong", "push_timing", "uneven", "forced_lift")
REPORTED_COURSES = ("obstacles_2cm", "obstacles_3cm", "obstacles_10cm")
ENTRY_KINDS = {"toe_entry", "foot_entry"}
REGISTERED_CHECKPOINTS = {"v18": _EARLIER["v18"]}


def episode_seed_base(seed):
    """Fresh episodes, disjoint from every earlier registered block."""
    return 6_000_000 + 1000 * seed


def box_outcome(arm):
    """Outcome class of one single-box replay (v14 diagnostic classes)."""
    if arm["cross_step"] is not None:
        survived = arm["survived_60_after_crossing"]
        if survived is True:
            return "success"
        if survived is None:
            return "censored_after_crossing"
        return "post_cross_fall_within_60"
    if not arm["fell"]:
        return "no_cross_no_fall"
    kinds = {
        c["kind"]
        for c in arm["positive_force_contacts"]
        if c["first_step"] <= arm["end_step"]
    }
    if kinds & ENTRY_KINDS:
        return "pre_cross_fall_with_entry_contact"
    if kinds:
        return "pre_cross_fall_with_other_contact"
    return "pre_cross_fall_without_loaded_contact"


def first_contact_kind(arm):
    contacts = arm["positive_force_contacts"]
    if not contacts:
        return "none"
    return min(contacts, key=lambda c: (c["first_tick"], c["link"]))["kind"]


def success(records, seed, policy):
    rows = records[seed]["policies"][policy]["box"]["records"]
    keys = [r["episode_seed"] for r in rows]
    return keys, np.array([box_outcome(r["3cm"]) == "success" for r in rows], float)


def fell(records, seed, policy, condition):
    """Episode keys and fall array; ``forced_lift`` means dose 0.4."""
    entry = records[seed]["policies"][policy]
    if condition == "forced_lift":
        rows = entry["forced_lift"][FORCED_LIFT_DOSE]["rows"]
        keys = list(range(len(rows)))
    elif condition == "reverse":
        rows = entry["reverse"]["rows"]
        keys = [r["episode_seed"] for r in rows]
    else:
        rows = entry["transfer"][condition]["rows"]
        keys = [r["episode_seed"] for r in rows]
    return keys, np.array([r["fell"] for r in rows], float)


def fall_interval(records, seed, policy, condition):
    _, values = fell(records, seed, policy, condition)
    return {"fall_ci95": list(wilson_interval(float(values.sum()), len(values)))}


def _sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check_provenance(records, outputs=Path("outputs")):
    problems = []
    for i, seed in enumerate(SEEDS):
        record = records[seed]
        base = episode_seed_base(seed)
        expected = list(range(base, base + EPISODES))
        if record.get("episode_seed_base") != base:
            problems.append(
                f"seed {seed}: episode base {record.get('episode_seed_base')} != {base}"
            )
        if record.get("episodes_per_condition") != EPISODES:
            problems.append(
                f"seed {seed}: {record.get('episodes_per_condition')} episodes "
                f"!= {EPISODES}"
            )
        if tuple(record.get("parts", ())) != PARTS:
            problems.append(f"seed {seed}: parts {record.get('parts')} != {PARTS}")
        if set(record.get("policies", {})) != set(POLICIES):
            problems.append(f"seed {seed}: policies {sorted(record['policies'])}")
            continue
        policies = record["policies"]
        for policy in POLICIES:
            entry = policies[policy]
            if entry.get("config") != CONFIG_NAMES[policy]:
                problems.append(f"seed {seed} {policy}: config {entry.get('config')}")
            digest = entry["checkpoint_sha256"]
            registered = REGISTERED_CHECKPOINTS.get(policy)
            if registered and not digest.startswith(registered[i]):
                problems.append(
                    f"seed {seed} {policy} checkpoint {digest[:16]} is not registered"
                )
            local = outputs / CONFIG_NAMES[policy] / f"seed_{seed}/checkpoints"
            for field, name in (
                ("checkpoint_sha256", "final_model.zip"),
                ("normalizer_sha256", "final_model_vecnormalize.pkl"),
            ):
                if (local / name).exists() and _sha256(local / name) != entry[field]:
                    problems.append(f"seed {seed} {policy}: {name} differs from record")
            for condition in (*entry["transfer"], "reverse"):
                keys, _ = fell(records, seed, policy, condition)
                if keys != expected:
                    problems.append(f"seed {seed} {policy} {condition}: episode seeds")
            for dose, lift in entry["forced_lift"].items():
                if len(lift["rows"]) != EPISODES:
                    problems.append(f"seed {seed} {policy} lift {dose}: row count")
            keys, _ = success(records, seed, policy)
            if keys != expected:
                problems.append(f"seed {seed} {policy} box: episode seeds")
            unmatched = sum(
                not r["3cm"].get("approach_matched") for r in entry["box"]["records"]
            )
            if unmatched:
                problems.append(f"seed {seed} {policy} box: {unmatched} unmatched")
        if (
            policies[CANDIDATE]["checkpoint_sha256"]
            == policies[CONTROL]["checkpoint_sha256"]
        ):
            problems.append(f"seed {seed}: v19 checkpoint is v18's")
        if (
            policies[CANDIDATE]["box"]["limb_collision"]
            != policies[CONTROL]["box"]["limb_collision"]
        ):
            problems.append(f"seed {seed}: collision settings differ between policies")
    return problems


def paired_difference(arrays, boot=2000, rng_seed=0):
    """Pooled mean of per-seed paired differences in points, within-seed bootstrap."""
    point = float(np.mean(np.concatenate(arrays))) * 100
    rng = np.random.default_rng(rng_seed)
    draws = [
        float(
            np.mean(
                np.concatenate([d[rng.integers(0, len(d), len(d))] for d in arrays])
            )
        )
        * 100
        for _ in range(boot)
    ]
    return {
        "points": point,
        "ci95": [float(np.percentile(draws, 2.5)), float(np.percentile(draws, 97.5))],
    }


def fall_difference(records, condition):
    diffs = []
    for seed in SEEDS:
        keys_a, a = fell(records, seed, CANDIDATE, condition)
        keys_b, b = fell(records, seed, CONTROL, condition)
        assert keys_a == keys_b, "episodes are not paired"
        diffs.append(a - b)
    return paired_difference(diffs)


def success_difference(records):
    diffs = []
    for seed in SEEDS:
        keys_a, a = success(records, seed, CANDIDATE)
        keys_b, b = success(records, seed, CONTROL)
        assert keys_a == keys_b, "episodes are not paired"
        diffs.append(a - b)
    return paired_difference(diffs)


def box_summary(rows):
    arms = [r["3cm"] for r in rows]
    outcomes = Counter(box_outcome(a) for a in arms)
    n = len(arms)
    wins = outcomes["success"]
    return {
        "episodes": n,
        "successes": wins,
        "success_ci95": list(wilson_interval(float(wins), n)),
        "crossed": sum(a["cross_step"] is not None for a in arms),
        "approached": sum(a["approach_step"] is not None for a in arms),
        "episode_falls": sum(a["fell"] for a in arms),
        "outcomes": dict(sorted(outcomes.items())),
        "first_contact": dict(
            sorted(Counter(first_contact_kind(a) for a in arms).items())
        ),
        "flat_arm_successes": sum(box_outcome(r["flat"]) == "success" for r in rows),
    }


def score(records):
    per_seed = {}
    for seed in SEEDS:
        policies = records[seed]["policies"]
        n = records[seed]["episodes_per_condition"]
        row = {"box": {}, "transfer": {}, "forced_lift": {}, "reverse": {}}
        for p in POLICIES:
            row["box"][p] = box_summary(policies[p]["box"]["records"])
        b18, b19 = row["box"][CONTROL], row["box"][CANDIDATE]
        row["primary_win"] = b19["success_ci95"][0] > b18["success_ci95"][1]
        for cond in policies[CONTROL]["transfer"]:
            s = {p: policies[p]["transfer"][cond]["summary"] for p in POLICIES}
            row["transfer"][cond] = {
                **{f"{p}_falls": s[p]["falls"] for p in POLICIES},
                **{f"{p}_ci95": s[p]["fall_ci95"] for p in POLICIES},
                **{f"{p}_displacement": s[p]["forward_displacement"] for p in POLICIES},
                "v19_below_v18": below(s[CANDIDATE], s[CONTROL]),
                "v19_above_v18": below(s[CONTROL], s[CANDIDATE]),
            }
        lift = {
            p: policies[p]["forced_lift"][FORCED_LIFT_DOSE]["summary"] for p in POLICIES
        }
        row["forced_lift"] = {
            **{f"{p}_falls": lift[p]["falls"] for p in POLICIES},
            **{f"{p}_ci95": lift[p]["fall_ci95"] for p in POLICIES},
            "v19_above_v18": below(lift[CONTROL], lift[CANDIDATE]),
        }
        rev = {p: fall_interval(records, seed, p, "reverse") for p in POLICIES}
        row["reverse"] = {
            **{
                f"{p}_falls": policies[p]["reverse"]["summary"]["falls"]
                for p in POLICIES
            },
            "v19_below_v18": below(rev[CANDIDATE], rev[CONTROL]),
            "v19_above_v18": below(rev[CONTROL], rev[CANDIDATE]),
        }
        flat = row["transfer"]["flat"]
        row["flat_ok"] = (
            flat["v19_falls"] - flat["v18_falls"]
        ) * 100 / n <= FLAT_FALL_POINTS and flat[
            "v19_displacement"
        ] >= FLAT_DISPLACEMENT_FRACTION * flat["v18_displacement"]
        row["course_win"] = row["transfer"][COURSE]["v19_below_v18"]
        per_seed[seed] = row

    wins = sum(r["primary_win"] for r in per_seed.values())
    primary = verdict(wins)
    course_wins = sum(r["course_win"] for r in per_seed.values())
    repeated = {
        "seeds_v19_below_v18": course_wins,
        "passes": course_wins >= REPEATED_COURSE_WINS,
    }
    flat_seeds = sum(r["flat_ok"] for r in per_seed.values())
    retention = {"flat": {"seeds_ok": flat_seeds, "passes": flat_seeds >= 4}}
    for cond in RETENTION_POOLED:
        pooled = fall_difference(records, cond)
        regressed = [
            s
            for s, r in per_seed.items()
            if (r["forced_lift"] if cond == "forced_lift" else r["transfer"][cond])[
                "v19_above_v18"
            ]
        ]
        retention[cond] = {
            "v19_minus_v18_points": pooled["points"],
            "ci95": pooled["ci95"],
            "seeds_clearly_regressed": regressed,
            "passes": pooled["ci95"][1] <= NONINFERIORITY_POINTS and not regressed,
        }
    adopt = (
        primary == "holds"
        and repeated["passes"]
        and all(r["passes"] for r in retention.values())
    )
    pooled_box = {
        p: box_summary(
            [r for s in SEEDS for r in records[s]["policies"][p]["box"]["records"]]
        )
        for p in POLICIES
    }
    return {
        "primary": {"wins": wins, "verdict": primary},
        "repeated_course": repeated,
        "retention": retention,
        "adopt_v19": adopt,
        "inspect_repeated_exposure": primary == "holds" and not repeated["passes"],
        "reported": {
            "box_success_v19_minus_v18": success_difference(records),
            "box_pooled": pooled_box,
            "reverse_v19_minus_v18": fall_difference(records, "reverse"),
            "flat_v19_minus_v18": fall_difference(records, "flat"),
            "courses_v19_minus_v18": {
                c: fall_difference(records, c) for c in REPORTED_COURSES
            },
            "course_displacement": {
                p: float(
                    np.mean(
                        [
                            per_seed[s]["transfer"][COURSE][f"{p}_displacement"]
                            for s in SEEDS
                        ]
                    )
                )
                for p in POLICIES
            },
        },
        "per_seed": per_seed,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dir", type=Path, required=True)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--outputs", type=Path, default=Path("outputs"))
    args = parser.parse_args()
    records = {s: _load_json(args.dir / f"v19_seed_{s}.json.gz") for s in SEEDS}
    problems = check_provenance(records, args.outputs)
    if problems:
        raise SystemExit("Provenance check failed:\n" + "\n".join(problems))
    scored = score(records)
    if args.out:
        args.out.write_text(json.dumps(scored, indent=2) + "\n")
    print(json.dumps({k: v for k, v in scored.items() if k != "per_seed"}, indent=2))
    for seed, row in scored["per_seed"].items():
        box = "/".join(str(row["box"][p]["successes"]) for p in POLICIES)
        cells = [f"box success v18/v19 {box}{'*' if row['primary_win'] else ''}"]
        for cond, v in row["transfer"].items():
            counts = "/".join(str(v[f"{p}_falls"]) for p in POLICIES)
            mark = "*" if v["v19_below_v18"] else "!" if v["v19_above_v18"] else ""
            cells.append(f"{cond}: {counts}{mark}")
        lift = row["forced_lift"]
        cells.append(f"lift {lift['v18_falls']}/{lift['v19_falls']}")
        rev = row["reverse"]
        cells.append(f"reverse {rev['v18_falls']}/{rev['v19_falls']}")
        print(seed, " | ".join(cells))


if __name__ == "__main__":
    main()
