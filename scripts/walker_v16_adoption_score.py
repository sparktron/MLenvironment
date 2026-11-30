"""Score the registered v16 adoption test (v16 vs frozen v14, fresh episodes).

Rules are the 2026-11-30 adoption pre-registration in
docs/walker_learning_history.md. All paired statistics are v16 - v14 in
points, pooled over 5 seeds x 200 episodes, with a 95% bootstrap interval
(2000 draws, rng seed 0) resampling episodes within seed.

1. Primary (push_180): holds when the interval lies entirely below -5 points
   and v16 falls less than v14 in at least 4/5 seeds; refuted when it lies
   entirely above -5 points; otherwise inconclusive.
2. Retention, all three must pass:
   a. Flat: v16 falls at most 10 points more than v14 and its displacement is
      at least 90% of v14's, each in at least 4/5 seeds.
   b. Uneven (2.5 cm): the pooled interval's upper end is at most +5 points,
      and in no seed does v16's Wilson fall interval lie entirely above v14's.
   c. Forced lift (dose 0.4): the same two conditions as uneven.
3. Adopt v16 only if the primary holds and all three retention checks pass.

Inputs are ``eval_seed_<s>.json.gz`` (walker_v14_evaluation.py) and
``gait_seed_<s>.json.gz`` (walker_gait_speed.py), both run with
``--policies v14,v16 --episodes 200 --episode-seed-base 2000000+1000*s``.
The scorer refuses to score unless the episode seeds, episode counts and both
policies' checkpoints match the registration and the recorders agree.
"""

import argparse
import json
from pathlib import Path

import numpy as np
from walker_gait_speed import gait_summary
from walker_v16_control_score import REGISTERED_V16_CHECKPOINTS
from walker_v16_score import REPORTED_TRANSFER, SEEDS, _load_json, below

POLICIES = ("v14", "v16")
EPISODES = 200
MARGIN_POINTS = 5.0
NONINFERIORITY_POINTS = 5.0
FLAT_FALL_POINTS = 10.0
FLAT_DISPLACEMENT_FRACTION = 0.9
FORCED_LIFT_DOSE = "0.4"
# First 16 hex digits of each final_model.zip SHA-256: frozen v14 from the
# 2026-11-29 pre-registration, v16 from the 2026-11-30 result.
REGISTERED_CHECKPOINTS = {
    "v14": (
        "dcc805f0225834b0",
        "c06c1e47c14262d4",
        "5e38e06b8f3c904f",
        "56f540dac2c3985c",
        "99e3ffdb96e44f1c",
    ),
    "v16": REGISTERED_V16_CHECKPOINTS,
}


def episode_seed_base(seed):
    """Fresh episodes: far from training, best-model eval and earlier tests."""
    return 2_000_000 + 1000 * seed


def load(directory, seed):
    return (
        _load_json(directory / f"eval_seed_{seed}.json.gz"),
        _load_json(directory / f"gait_seed_{seed}.json.gz"),
    )


def falls(evals, seed, condition):
    """Paired v14 and v16 fall arrays; ``forced_lift`` means dose 0.4."""
    policies = evals[seed]["policies"]
    if condition == "forced_lift":
        arrays = [
            policies[p]["forced_lift"][FORCED_LIFT_DOSE]["rows"] for p in POLICIES
        ]
        assert len(arrays[0]) == len(arrays[1]), "forced-lift episodes are not paired"
    else:
        arrays = [policies[p]["transfer"][condition]["rows"] for p in POLICIES]
        assert [r["episode_seed"] for r in arrays[0]] == [
            r["episode_seed"] for r in arrays[1]
        ], "episodes are not paired"
    return tuple(np.array([r["fell"] for r in rows], float) for rows in arrays)


def summary(evals, seed, policy, condition):
    entry = evals[seed]["policies"][policy]
    if condition == "forced_lift":
        return entry["forced_lift"][FORCED_LIFT_DOSE]["summary"]
    return entry["transfer"][condition]["summary"]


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
            if not digest.startswith(REGISTERED_CHECKPOINTS[policy][i]):
                problems.append(
                    f"seed {seed} {policy} checkpoint {digest[:16]} is not registered"
                )
            if gaits[seed]["policies"][policy]["checkpoint_sha256"] != digest:
                problems.append(f"seed {seed} {policy}: recorders used other files")
            for cond in ("flat", "push_180"):
                rows = evals[seed]["policies"][policy]["transfer"][cond]["rows"]
                if [r["episode_seed"] for r in rows] != expected:
                    problems.append(f"seed {seed} {policy} {cond}: episode seeds")
                a = sum(r["fell"] for r in rows)
                b = sum(
                    r["fell"]
                    for r in gaits[seed]["policies"][policy]["conditions"][cond]
                )
                if a != b:
                    problems.append(
                        f"seed {seed} {policy} {cond}: eval {a} != gait {b}"
                    )
    return problems


def paired_difference(evals, condition, boot=2000, rng_seed=0):
    """Pooled v16 - v14 fall rate in points, bootstrapping within seed."""
    diffs = []
    for seed in SEEDS:
        v14, v16 = falls(evals, seed, condition)
        diffs.append(v16 - v14)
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
                "v16_below_v14": below(s["v16"], s["v14"]),
                "v16_above_v14": below(s["v14"], s["v16"]),
            }
        for dose in policies["v14"]["forced_lift"]:
            s = {p: policies[p]["forced_lift"][dose]["summary"] for p in POLICIES}
            row["forced_lift"][dose] = {
                **{f"{p}_falls": s[p]["falls"] for p in POLICIES},
                **{f"{p}_ci95": s[p]["fall_ci95"] for p in POLICIES},
                "v16_above_v14": below(s["v14"], s["v16"]),
            }
        for cond in ("flat", "push_180"):
            row["gait"][cond] = {
                p: gait_summary(gaits[seed]["policies"][p]["conditions"][cond])
                for p in POLICIES
            }
        flat = row["transfer"]["flat"]
        p180 = row["transfer"]["push_180"]
        row["v16_fewer_push_falls"] = p180["v16_falls"] < p180["v14_falls"]
        row["flat_falls_ok"] = (
            flat["v16_falls"] - flat["v14_falls"]
        ) * 100 / n <= FLAT_FALL_POINTS
        row["flat_displacement_ok"] = (
            flat["v16_displacement"]
            >= FLAT_DISPLACEMENT_FRACTION * flat["v14_displacement"]
        )
        row["uneven_clear_regression"] = row["transfer"]["uneven"]["v16_above_v14"]
        row["forced_lift_clear_regression"] = row["forced_lift"][FORCED_LIFT_DOSE][
            "v16_above_v14"
        ]
        per_seed[seed] = row

    pooled = {
        cond: paired_difference(evals, cond)
        for cond in ("push_180", "flat", "uneven", "forced_lift")
    }
    direction = sum(r["v16_fewer_push_falls"] for r in per_seed.values())
    primary = primary_verdict(pooled["push_180"]["ci95"], direction)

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
        upper = pooled[cond]["ci95"][1]
        regressed = [s for s, r in per_seed.items() if r[f"{cond}_clear_regression"]]
        retention[cond] = {
            "pooled_upper_points": upper,
            "pooled_noninferior": upper <= NONINFERIORITY_POINTS,
            "seeds_clearly_regressed": regressed,
            "passes": upper <= NONINFERIORITY_POINTS and not regressed,
        }
    return {
        "primary": {
            "v16_minus_v14_points": pooled["push_180"]["points"],
            "ci95": pooled["push_180"]["ci95"],
            "seeds_v16_fewer_falls": direction,
            "verdict": primary,
        },
        "retention": retention,
        "adopt_v16": primary == "holds"
        and all(r["passes"] for r in retention.values()),
        "reported": {"pooled": pooled},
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
        cells = [f"cadence {g['v14']['cadence_hz']:.2f}->{g['v16']['cadence_hz']:.2f}"]
        for cond, v in row["transfer"].items():
            mark = "*" if v["v16_below_v14"] else "!" if v["v16_above_v14"] else ""
            cells.append(f"{cond}: {v['v14_falls']}->{v['v16_falls']}{mark}")
        lift = row["forced_lift"][FORCED_LIFT_DOSE]
        mark = "!" if lift["v16_above_v14"] else ""
        cells.append(f"lift {lift['v14_falls']}->{lift['v16_falls']}{mark}")
        print(seed, " | ".join(cells))


if __name__ == "__main__":
    main()
