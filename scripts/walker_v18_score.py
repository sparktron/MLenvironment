"""Score the registered v18 test (v17 plus swing perturbation, vs v14 and v17).

Rules are the 2026-12-02 v18 pre-registration in
docs/walker_learning_history.md. All paired statistics are in points, pooled
over 5 seeds x 200 fresh episodes, with a 95% bootstrap interval (2000 draws,
rng seed 0) resampling episodes within seed.

0. Gate (cadence kept): v18's mean flat cadence is at least 5.5 Hz in at least
   4/5 seeds. It decides whether the result is read as a cadence continuation;
   it does not change the adoption verdict.
1. Primary (push_180, v18 - v14): holds when the interval lies entirely below
   -5 points and v18 falls less than v14 in at least 4/5 seeds; refuted when
   it lies entirely above -5 points; otherwise inconclusive.
2. Retention against v14, all three must pass:
   a. Flat: v18 falls at most 10 points more than v14 and its displacement is
      at least 90% of v14's, each in at least 4/5 seeds.
   b. Uneven (2.5 cm): the pooled interval's upper end is at most +5 points,
      and in no seed does v18's Wilson fall interval lie entirely above v14's.
   c. Forced lift (dose 0.4): the same two conditions as uneven.
3. Adopt v18 only if the primary holds and all three retention checks pass.
4. Secondary, against v17 (informs the reading only):
   a. Push gain kept: v18 - v17 on push_180 has upper end at most +5 points.
   b. Uneven gain kept: v18 - v17 on uneven has upper end at most +5 points.
   c. Lift trained: v18 - v17 on forced lift has upper end below 0.

Inputs are ``eval_seed_<s>.json.gz`` (walker_v14_evaluation.py) and
``gait_seed_<s>.json.gz`` (walker_gait_speed.py), both run with
``--policies v14,v17,v18 --episodes 200 --episode-seed-base 4000000+1000*s``.
The scorer refuses to score unless the episode seeds, episode counts and the
v14 and v17 checkpoints match the registration and the recorders agree.
"""

import argparse
import json
from pathlib import Path

import numpy as np
from walker_gait_speed import gait_summary
from walker_v16_adoption_score import REGISTERED_CHECKPOINTS as _EARLIER
from walker_v16_score import REPORTED_TRANSFER, SEEDS, _load_json, below

BASELINE, REFERENCE, CANDIDATE = "v14", "v17", "v18"
POLICIES = (BASELINE, REFERENCE, CANDIDATE)
EPISODES = 200
GATE_MIN_CADENCE_HZ = 5.5
MARGIN_POINTS = 5.0
NONINFERIORITY_POINTS = 5.0
FLAT_FALL_POINTS = 10.0
FLAT_DISPLACEMENT_FRACTION = 0.9
FORCED_LIFT_DOSE = "0.4"
POOLED_CONDITIONS = ("push_180", "flat", "uneven", "forced_lift")
# First 16 hex digits of each final_model.zip SHA-256: v14 as registered on
# 2026-11-29, v17 from the 2026-12-01 result.
REGISTERED_CHECKPOINTS = {
    "v14": _EARLIER["v14"],
    "v17": (
        "3610f72d27a19b40",
        "7272ae54c889c996",
        "fe778282302b012e",
        "613c218a582cbdb5",
        "b4e1e3bb819bba16",
    ),
}


def episode_seed_base(seed):
    """Fresh episodes, disjoint from the adoption and v17 tests' blocks."""
    return 4_000_000 + 1000 * seed


def load(directory, seed):
    return (
        _load_json(directory / f"eval_seed_{seed}.json.gz"),
        _load_json(directory / f"gait_seed_{seed}.json.gz"),
    )


def fell(evals, seed, policy, condition):
    """Episode keys and fall array; ``forced_lift`` means dose 0.4."""
    entry = evals[seed]["policies"][policy]
    if condition == "forced_lift":
        rows = entry["forced_lift"][FORCED_LIFT_DOSE]["rows"]
        keys = list(range(len(rows)))
    else:
        rows = entry["transfer"][condition]["rows"]
        keys = [r["episode_seed"] for r in rows]
    return keys, np.array([r["fell"] for r in rows], float)


def check_provenance(evals, gaits):
    """Episode seeds, counts and checkpoints must match the registration."""
    problems = []
    for i, seed in enumerate(SEEDS):
        base = episode_seed_base(seed)
        for name, record in (("eval", evals[seed]), ("gait", gaits[seed])):
            if record.get("episode_seed_base") != base:
                problems.append(
                    f"seed {seed} {name}: episode base "
                    f"{record.get('episode_seed_base')} != {base}"
                )
            if record.get("episodes_per_condition") != EPISODES:
                problems.append(
                    f"seed {seed} {name}: {record.get('episodes_per_condition')} "
                    f"episodes != {EPISODES}"
                )
        expected = list(range(base, base + EPISODES))
        for policy in POLICIES:
            digest = evals[seed]["policies"][policy]["checkpoint_sha256"]
            registered = REGISTERED_CHECKPOINTS.get(policy)
            if registered and not digest.startswith(registered[i]):
                problems.append(
                    f"seed {seed} {policy} checkpoint {digest[:16]} is not registered"
                )
            if gaits[seed]["policies"][policy]["checkpoint_sha256"] != digest:
                problems.append(f"seed {seed} {policy}: recorders used other files")
            for cond in ("flat", "push_180"):
                keys, values = fell(evals, seed, policy, cond)
                if keys != expected:
                    problems.append(f"seed {seed} {policy} {cond}: episode seeds")
                b = sum(
                    r["fell"]
                    for r in gaits[seed]["policies"][policy]["conditions"][cond]
                )
                if int(values.sum()) != b:
                    problems.append(
                        f"seed {seed} {policy} {cond}: eval {int(values.sum())} "
                        f"!= gait {b}"
                    )
    return problems


def paired_difference(evals, condition, minuend, subtrahend, boot=2000, rng_seed=0):
    """Pooled ``minuend - subtrahend`` fall rate in points, within-seed bootstrap."""
    diffs = []
    for seed in SEEDS:
        keys_a, a = fell(evals, seed, minuend, condition)
        keys_b, b = fell(evals, seed, subtrahend, condition)
        assert keys_a == keys_b, "episodes are not paired"
        diffs.append(a - b)
    point = float(np.mean(np.concatenate(diffs))) * 100
    rng = np.random.default_rng(rng_seed)
    draws = [
        float(
            np.mean(np.concatenate([d[rng.integers(0, len(d), len(d))] for d in diffs]))
        )
        * 100
        for _ in range(boot)
    ]
    return {
        "points": point,
        "ci95": [float(np.percentile(draws, 2.5)), float(np.percentile(draws, 97.5))],
    }


def primary_verdict(ci95, direction_seeds):
    if ci95[1] < -MARGIN_POINTS and direction_seeds >= 4:
        return "holds"
    if ci95[0] > -MARGIN_POINTS:
        return "refuted"
    return "inconclusive"


def score(evals, gaits):
    per_seed = {}
    for seed in SEEDS:
        policies = evals[seed]["policies"]
        n = evals[seed]["episodes_per_condition"]
        row = {"transfer": {}, "gait": {}, "forced_lift": {}}
        for cond in REPORTED_TRANSFER:
            s = {p: policies[p]["transfer"][cond]["summary"] for p in POLICIES}
            row["transfer"][cond] = {
                **{f"{p}_falls": s[p]["falls"] for p in POLICIES},
                **{f"{p}_ci95": s[p]["fall_ci95"] for p in POLICIES},
                **{f"{p}_displacement": s[p]["forward_displacement"] for p in POLICIES},
                **{f"{p}_return": s[p]["return"] for p in POLICIES},
                "v18_below_v14": below(s[CANDIDATE], s[BASELINE]),
                "v18_above_v14": below(s[BASELINE], s[CANDIDATE]),
                "v18_below_v17": below(s[CANDIDATE], s[REFERENCE]),
                "v18_above_v17": below(s[REFERENCE], s[CANDIDATE]),
            }
        for dose in policies[BASELINE]["forced_lift"]:
            s = {p: policies[p]["forced_lift"][dose]["summary"] for p in POLICIES}
            row["forced_lift"][dose] = {
                **{f"{p}_falls": s[p]["falls"] for p in POLICIES},
                **{f"{p}_ci95": s[p]["fall_ci95"] for p in POLICIES},
                "v18_above_v14": below(s[BASELINE], s[CANDIDATE]),
                "v18_below_v17": below(s[CANDIDATE], s[REFERENCE]),
            }
        for cond in ("flat", "push_180"):
            row["gait"][cond] = {
                p: gait_summary(gaits[seed]["policies"][p]["conditions"][cond])
                for p in POLICIES
            }
        flat = row["transfer"]["flat"]
        p180 = row["transfer"]["push_180"]
        row["gate_cadence_ok"] = (
            row["gait"]["flat"][CANDIDATE]["cadence_hz"] >= GATE_MIN_CADENCE_HZ
        )
        row["v18_fewer_push_falls"] = p180["v18_falls"] < p180["v14_falls"]
        row["flat_falls_ok"] = (
            flat["v18_falls"] - flat["v14_falls"]
        ) * 100 / n <= FLAT_FALL_POINTS
        row["flat_displacement_ok"] = (
            flat["v18_displacement"]
            >= FLAT_DISPLACEMENT_FRACTION * flat["v14_displacement"]
        )
        row["uneven_clear_regression"] = row["transfer"]["uneven"]["v18_above_v14"]
        row["forced_lift_clear_regression"] = row["forced_lift"][FORCED_LIFT_DOSE][
            "v18_above_v14"
        ]
        per_seed[seed] = row

    vs_v14 = {
        c: paired_difference(evals, c, CANDIDATE, BASELINE) for c in POOLED_CONDITIONS
    }
    vs_v17 = {
        c: paired_difference(evals, c, CANDIDATE, REFERENCE) for c in POOLED_CONDITIONS
    }
    v17_vs_v14 = {
        c: paired_difference(evals, c, REFERENCE, BASELINE) for c in POOLED_CONDITIONS
    }
    gate = sum(r["gate_cadence_ok"] for r in per_seed.values())
    direction = sum(r["v18_fewer_push_falls"] for r in per_seed.values())
    primary = primary_verdict(vs_v14["push_180"]["ci95"], direction)

    falls_ok = sum(r["flat_falls_ok"] for r in per_seed.values())
    disp_ok = sum(r["flat_displacement_ok"] for r in per_seed.values())
    retention = {
        "flat": {
            "falls_within_10pts_seeds": falls_ok,
            "displacement_at_least_90pct_seeds": disp_ok,
            "passes": falls_ok >= 4 and disp_ok >= 4,
        }
    }
    for cond in ("uneven", "forced_lift"):
        upper = vs_v14[cond]["ci95"][1]
        regressed = [s for s, r in per_seed.items() if r[f"{cond}_clear_regression"]]
        retention[cond] = {
            "pooled_upper_points": upper,
            "pooled_noninferior": upper <= NONINFERIORITY_POINTS,
            "seeds_clearly_regressed": regressed,
            "passes": upper <= NONINFERIORITY_POINTS and not regressed,
        }
    return {
        "gate": {"v18_seeds_at_or_above_5.5Hz": gate, "passes": gate >= 4},
        "primary": {
            "v18_minus_v14_points": vs_v14["push_180"]["points"],
            "ci95": vs_v14["push_180"]["ci95"],
            "seeds_v18_fewer_falls": direction,
            "verdict": primary,
        },
        "retention": retention,
        "adopt_v18": primary == "holds"
        and all(r["passes"] for r in retention.values()),
        "secondary": {
            "push_gain_kept": {
                "v18_minus_v17_points": vs_v17["push_180"]["points"],
                "ci95": vs_v17["push_180"]["ci95"],
                "holds": vs_v17["push_180"]["ci95"][1] <= NONINFERIORITY_POINTS,
            },
            "uneven_gain_kept": {
                "v18_minus_v17_points": vs_v17["uneven"]["points"],
                "ci95": vs_v17["uneven"]["ci95"],
                "holds": vs_v17["uneven"]["ci95"][1] <= NONINFERIORITY_POINTS,
            },
            "lift_trained": {
                "v18_minus_v17_points": vs_v17["forced_lift"]["points"],
                "ci95": vs_v17["forced_lift"]["ci95"],
                "holds": vs_v17["forced_lift"]["ci95"][1] < 0.0,
            },
        },
        "reported": {
            "pooled_v18_minus_v14": vs_v14,
            "pooled_v18_minus_v17": vs_v17,
            "pooled_v17_minus_v14": v17_vs_v14,
        },
        "per_seed": per_seed,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dir", type=Path, required=True)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    evals, gaits = {}, {}
    for seed in SEEDS:
        evals[seed], gaits[seed] = load(args.dir, seed)
    problems = check_provenance(evals, gaits)
    if problems:
        raise SystemExit("Provenance check failed:\n" + "\n".join(problems))
    scored = score(evals, gaits)
    text = json.dumps(scored, indent=2) + "\n"
    if args.out:
        args.out.write_text(text)
    print(json.dumps({k: v for k, v in scored.items() if k != "per_seed"}, indent=2))
    for seed, row in scored["per_seed"].items():
        g = row["gait"]["flat"]
        cadence = "/".join(f"{g[p]['cadence_hz']:.2f}" for p in POLICIES)
        cells = [f"cadence v14/v17/v18 {cadence}"]
        for cond, v in row["transfer"].items():
            counts = "/".join(str(v[f"{p}_falls"]) for p in POLICIES)
            mark = "*" if v["v18_below_v14"] else "!" if v["v18_above_v14"] else ""
            cells.append(f"{cond}: {counts}{mark}")
        lift = row["forced_lift"][FORCED_LIFT_DOSE]
        counts = "/".join(str(lift[f"{p}_falls"]) for p in POLICIES)
        cells.append(f"lift {counts}{'!' if lift['v18_above_v14'] else ''}")
        print(seed, " | ".join(cells))


if __name__ == "__main__":
    main()
