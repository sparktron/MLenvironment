"""Score the registered v20 obstacle test (v20 vs frozen v18; v19 reported).

Rules are the 2026-12-06 v20 pre-registration in
docs/walker_learning_history.md: v19's decision rules and readings
(``walker_v19_score``, including its freeze-addendum readings), with v20 as
the candidate and v18 as the control.

1. Primary: a seed is a win when v20's 95% Wilson single-box success interval
   lies entirely above v18's. 4-5 wins holds, 0-1 refuted, else inconclusive.
2. Repeated course: v20's Wilson fall interval on ``obstacles_3cm`` lies
   entirely below v18's in at least 3/5 seeds.
3. Retention: flat (same-seed falls within +10 points and displacement at
   least 90%, in at least 4/5 seeds); push_180, push_strong, push_timing,
   uneven and forced lift 0.4 (pooled paired v20 - v18 fall difference with
   95% upper end at most +5 points, and no seed whose v20 fall interval lies
   entirely above v18's).
4. Adopt v20 only if all of the above pass.

Pairing treatment (registered in advance). Any single-box replay that fails
the proximity pairing check is scored by its observed outcome. The verdict
(primary plus adoption) is recomputed with every unmatched replay counted as
a failure and again as a success; if the three verdicts differ, the result
is "unresolved". Unmatched replays do not stop scoring.

Reported, not scored: v20 - v19 pooled differences in single-box success and
in falls on each push condition; the reverse pulse, box outcome classes,
first contact types, course falls and distance for all three policies.

Pooled intervals: 2000 bootstrap draws, rng seed 0, resampling paired
episodes within seed. Input is ``v20_seed_<s>.json.gz`` from
walker_v20_evaluation.py with default arguments. The scorer refuses to score
unless episode seeds, counts, parts and the proximity threshold match the
registration, v18 and v19 checkpoints are the registered ones and, where
``outputs/`` holds the v20 checkpoints, they match the records.
"""

from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path

import numpy as np
from walker_v16_score import SEEDS, _load_json, below, verdict
from walker_v19_score import (
    COURSE,
    EPISODES,
    FLAT_DISPLACEMENT_FRACTION,
    FLAT_FALL_POINTS,
    FORCED_LIFT_DOSE,
    NONINFERIORITY_POINTS,
    PARTS,
    REPEATED_COURSE_WINS,
    REPORTED_COURSES,
    RETENTION_POOLED,
    _sha256,
    box_summary,
    fall_interval,
    fell,
    paired_difference,
    success,
)
from walker_v19_score import REGISTERED_CHECKPOINTS as _EARLIER

CONTROL, CANDIDATE, REFERENCE = "v18", "v20", "v19"
POLICIES = (CONTROL, CANDIDATE, REFERENCE)
CONFIG_NAMES = {
    "v18": "walker_reward_v18_swing_perturbation_continuation",
    "v19": "walker_reward_v19_obstacle_continuation",
    "v20": "walker_reward_v20_obstacle_push_protected",
}
PROXIMITY_M = 0.02
PUSH_CONDITIONS = ("push_180", "push_strong", "push_timing")
TREATMENTS = ("observed", "fail", "succeed")
# First 16 hex digits of each final_model.zip SHA-256; v19 from
# docs/experiments/v19_obstacle_continuation_2026-12-05/training_complete.txt.
REGISTERED_CHECKPOINTS = {
    "v18": _EARLIER["v18"],
    "v19": (
        "0fc97c828cf1546b",
        "14867ea8e5b69855",
        "feb2da75efbecc52",
        "b9b68763e16ddfc5",
        "eb57ff68283565df",
    ),
}


def episode_seed_base(seed):
    """Fresh episodes, disjoint from every earlier registered block."""
    return 8_000_000 + 1000 * seed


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
        if record.get("proximity_m") != PROXIMITY_M:
            problems.append(f"seed {seed}: proximity {record.get('proximity_m')}")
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
            if any(
                "first_proximity_step" not in r["3cm"] for r in entry["box"]["records"]
            ):
                problems.append(f"seed {seed} {policy} box: no proximity record")
        digests = {p: policies[p]["checkpoint_sha256"] for p in POLICIES}
        if len(set(digests.values())) != len(POLICIES):
            problems.append(f"seed {seed}: two policies share a checkpoint")
        if len({policies[p]["box"]["limb_collision"] for p in POLICIES}) != 1:
            problems.append(f"seed {seed}: collision settings differ between policies")
    return problems


def unmatched(records):
    return {
        (seed, policy, r["episode_seed"])
        for seed, record in records.items()
        for policy, entry in record["policies"].items()
        for r in entry["box"]["records"]
        if not r["3cm"]["approach_matched"]
    }


def apply(records, treatment):
    """Return a copy with every unmatched replay treated as ``treatment``."""
    if treatment not in TREATMENTS:
        raise ValueError(f"unknown treatment {treatment}")
    out = copy.deepcopy(records)
    for seed, policy, episode_seed in unmatched(records):
        rows = out[seed]["policies"][policy]["box"]["records"]
        (row,) = [r for r in rows if r["episode_seed"] == episode_seed]
        arm = row["3cm"]
        arm["treatment"] = treatment
        if treatment == "fail":
            arm.update(cross_step=None, survived_60_after_crossing=None, fell=True)
        elif treatment == "succeed":
            arm.update(
                cross_step=arm["cross_step"] or arm["end_step"],
                survived_60_after_crossing=True,
                fell=False,
            )
    return out


def fall_difference(records, condition, a=CANDIDATE, b=CONTROL):
    diffs = []
    for seed in SEEDS:
        keys_a, fa = fell(records, seed, a, condition)
        keys_b, fb = fell(records, seed, b, condition)
        assert keys_a == keys_b, "episodes are not paired"
        diffs.append(fa - fb)
    return paired_difference(diffs)


def success_difference(records, a=CANDIDATE, b=CONTROL):
    diffs = []
    for seed in SEEDS:
        keys_a, sa = success(records, seed, a)
        keys_b, sb = success(records, seed, b)
        assert keys_a == keys_b, "episodes are not paired"
        diffs.append(sa - sb)
    return paired_difference(diffs)


def _seed_row(policies, n, seed, records):
    row = {"box": {}, "transfer": {}, "forced_lift": {}, "reverse": {}}
    for p in POLICIES:
        row["box"][p] = box_summary(policies[p]["box"]["records"])
    row["primary_win"] = (
        row["box"][CANDIDATE]["success_ci95"][0]
        > row["box"][CONTROL]["success_ci95"][1]
    )
    for cond in policies[CONTROL]["transfer"]:
        s = {p: policies[p]["transfer"][cond]["summary"] for p in POLICIES}
        row["transfer"][cond] = {
            **{f"{p}_falls": s[p]["falls"] for p in POLICIES},
            **{f"{p}_ci95": s[p]["fall_ci95"] for p in POLICIES},
            **{f"{p}_displacement": s[p]["forward_displacement"] for p in POLICIES},
            "below_control": below(s[CANDIDATE], s[CONTROL]),
            "above_control": below(s[CONTROL], s[CANDIDATE]),
        }
    lift = {
        p: policies[p]["forced_lift"][FORCED_LIFT_DOSE]["summary"] for p in POLICIES
    }
    row["forced_lift"] = {
        **{f"{p}_falls": lift[p]["falls"] for p in POLICIES},
        **{f"{p}_ci95": lift[p]["fall_ci95"] for p in POLICIES},
        "above_control": below(lift[CONTROL], lift[CANDIDATE]),
    }
    rev = {p: fall_interval(records, seed, p, "reverse") for p in POLICIES}
    row["reverse"] = {
        **{f"{p}_falls": policies[p]["reverse"]["summary"]["falls"] for p in POLICIES},
        "below_control": below(rev[CANDIDATE], rev[CONTROL]),
        "above_control": below(rev[CONTROL], rev[CANDIDATE]),
    }
    flat = row["transfer"]["flat"]
    row["flat_ok"] = (
        flat[f"{CANDIDATE}_falls"] - flat[f"{CONTROL}_falls"]
    ) * 100 / n <= FLAT_FALL_POINTS and flat[
        f"{CANDIDATE}_displacement"
    ] >= FLAT_DISPLACEMENT_FRACTION * flat[f"{CONTROL}_displacement"]
    row["course_win"] = row["transfer"][COURSE]["below_control"]
    return row


def score(records):
    per_seed = {
        seed: _seed_row(
            records[seed]["policies"],
            records[seed]["episodes_per_condition"],
            seed,
            records,
        )
        for seed in SEEDS
    }
    wins = sum(r["primary_win"] for r in per_seed.values())
    primary = verdict(wins)
    course_wins = sum(r["course_win"] for r in per_seed.values())
    repeated = {
        "seeds_below_control": course_wins,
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
                "above_control"
            ]
        ]
        retention[cond] = {
            "v20_minus_v18_points": pooled["points"],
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
        "adopt_v20": adopt,
        "reported": {
            "box_success_v20_minus_v18": success_difference(records),
            "box_success_v20_minus_v19": success_difference(
                records, CANDIDATE, REFERENCE
            ),
            "push_falls_v20_minus_v19": {
                c: fall_difference(records, c, CANDIDATE, REFERENCE)
                for c in PUSH_CONDITIONS
            },
            "box_pooled": pooled_box,
            "reverse_v20_minus_v18": fall_difference(records, "reverse"),
            "flat_v20_minus_v18": fall_difference(records, "flat"),
            "courses_v20_minus_v18": {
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


def verdict_of(scored):
    return {"primary": scored["primary"]["verdict"], "adopt_v20": scored["adopt_v20"]}


def score_with_pairing(records):
    found = sorted(unmatched(records))
    results = {t: score(apply(records, t)) for t in TREATMENTS}
    verdicts = {t: verdict_of(s) for t, s in results.items()}
    stable = all(v == verdicts["observed"] for v in verdicts.values())
    return {
        **results["observed"],
        "pairing": {
            "proximity_m": PROXIMITY_M,
            "unmatched": [list(k) for k in found],
            "scored_treatment": "observed",
            "verdicts": verdicts,
            "primary_wins": {t: s["primary"]["wins"] for t, s in results.items()},
            "verdict_stable": stable,
            "result": verdicts["observed"] if stable else "unresolved",
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dir", type=Path, required=True)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--outputs", type=Path, default=Path("outputs"))
    args = parser.parse_args()
    records = {s: _load_json(args.dir / f"v20_seed_{s}.json.gz") for s in SEEDS}
    problems = check_provenance(records, args.outputs)
    if problems:
        raise SystemExit("Provenance check failed:\n" + "\n".join(problems))
    scored = score_with_pairing(records)
    if args.out:
        args.out.write_text(json.dumps(scored, indent=2) + "\n")
    print(json.dumps({k: v for k, v in scored.items() if k != "per_seed"}, indent=2))
    for seed, row in scored["per_seed"].items():
        box = "/".join(str(row["box"][p]["successes"]) for p in POLICIES)
        cells = [f"box v18/v20/v19 {box}{'*' if row['primary_win'] else ''}"]
        for cond, v in row["transfer"].items():
            counts = "/".join(str(v[f"{p}_falls"]) for p in POLICIES)
            mark = "*" if v["below_control"] else "!" if v["above_control"] else ""
            cells.append(f"{cond}: {counts}{mark}")
        lift = "/".join(str(row["forced_lift"][f"{p}_falls"]) for p in POLICIES)
        cells.append(f"lift {lift}")
        rev = "/".join(str(row["reverse"][f"{p}_falls"]) for p in POLICIES)
        cells.append(f"reverse {rev}")
        print(seed, " | ".join(cells))


if __name__ == "__main__":
    main()
