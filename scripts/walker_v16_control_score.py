"""Score the registered v16 attribution control (v16 vs unchanged-v14 continuation).

Rules are the 2026-11-30 pre-registration in docs/walker_learning_history.md:

1. Gate (separation): the control's mean flat cadence is at most 4.5 Hz in at
   least 4/5 seeds, else the test is void (the control drifted toward v16's
   cadence and no longer isolates it).
2. Primary: D = pooled paired push_180 fall difference, v16 - control, in
   points over 500 paired episodes, with a 95% bootstrap interval resampling
   episodes within seed.
   - Cadence credited: the interval lies entirely below -5 points and v16
     falls less than the control in at least 4/5 seeds.
   - Refuted (extra training explains the gain): the interval lies entirely
     above -5 points.
   - Otherwise inconclusive.

Inputs are ``eval_seed_<s>.json.gz`` (walker_v14_evaluation.py) and
``gait_seed_<s>.json.gz`` (walker_gait_speed.py), both run with
``--policies v14,v16,v14ctl``. Frozen v14 and v16 must reproduce their
registered fall counts and v16 its registered checkpoints; the scorer refuses
to score otherwise.
"""

import argparse
import json
from pathlib import Path

import numpy as np
from walker_gait_speed import gait_summary
from walker_v16_score import REPORTED_TRANSFER, SEEDS, _load_json, below

CONTROL = "v14ctl"
POLICIES = ("v14", "v16", CONTROL)
GATE_MAX_CADENCE_HZ = 4.5
MARGIN_POINTS = 5.0
# Registered counts, 100 episodes each: v14 from the 2026-11-27 result, v16
# from the 2026-11-30 result.
REGISTERED_FALLS = {
    "v14": {"push_180": (26, 27, 21, 29, 28), "flat": (12, 5, 6, 8, 3)},
    "v16": {"push_180": (1, 13, 11, 8, 0), "flat": (0, 1, 2, 5, 0)},
}
# First 16 hex digits of v16's final_model.zip SHA-256 (2026-11-30 result).
REGISTERED_V16_CHECKPOINTS = (
    "3850c8828f18bad2",
    "d187257b7fcc4529",
    "c7a05dbc844b8325",
    "8b0329a1f2ad6007",
    "eb7282bdd2eb8e56",
)


def load(directory, seed):
    return (
        _load_json(directory / f"eval_seed_{seed}.json.gz"),
        _load_json(directory / f"gait_seed_{seed}.json.gz"),
    )


def fell(evals, seed, policy, condition):
    rows = evals[seed]["policies"][policy]["transfer"][condition]["rows"]
    return [r["episode_seed"] for r in rows], np.array([r["fell"] for r in rows], float)


def check_reproduction(evals, gaits):
    """v14 and v16 must match their registered counts; recorders must agree."""
    problems = []
    for i, seed in enumerate(SEEDS):
        digest = evals[seed]["policies"]["v16"]["checkpoint_sha256"]
        if not digest.startswith(REGISTERED_V16_CHECKPOINTS[i]):
            problems.append(
                f"seed {seed} v16 checkpoint {digest[:16]} is not registered"
            )
        for policy, registered in REGISTERED_FALLS.items():
            for cond, counts in registered.items():
                got = evals[seed]["policies"][policy]["transfer"][cond]["summary"][
                    "falls"
                ]
                if got != counts[i]:
                    problems.append(
                        f"seed {seed} {policy} {cond}: {got} != {counts[i]}"
                    )
        for policy in POLICIES:
            for cond in ("flat", "push_180"):
                a = int(fell(evals, seed, policy, cond)[1].sum())
                b = sum(
                    r["fell"]
                    for r in gaits[seed]["policies"][policy]["conditions"][cond]
                )
                if a != b:
                    problems.append(
                        f"seed {seed} {policy} {cond}: eval {a} != gait {b}"
                    )
    return problems


def paired(evals, condition, boot=2000, rng_seed=0):
    """Pooled paired statistics in points, bootstrapping episodes within seed.

    Returns v16 - control, control - v14, v16 - v14, and the share of v16's
    gain over v14 that the control does not reach,
    (control - v16) / (v14 - v16).
    """
    per_seed = []
    for seed in SEEDS:
        arrays = {}
        episodes = None
        for policy in POLICIES:
            eps, values = fell(evals, seed, policy, condition)
            assert episodes is None or eps == episodes, "episodes are not paired"
            episodes = eps
            arrays[policy] = values
        per_seed.append(arrays)

    def stats(index):
        means = {
            p: float(
                np.mean(np.concatenate([a[p][i] for a, i in zip(per_seed, index)]))
            )
            for p in POLICIES
        }
        gain = means["v14"] - means["v16"]
        return {
            "v16_minus_control": (means["v16"] - means[CONTROL]) * 100,
            "control_minus_v14": (means[CONTROL] - means["v14"]) * 100,
            "v16_minus_v14": (means["v16"] - means["v14"]) * 100,
            "share_attributable_to_cadence": (
                (means[CONTROL] - means["v16"]) / gain if gain else float("nan")
            ),
        }

    sizes = [len(a["v14"]) for a in per_seed]
    point = stats([np.arange(n) for n in sizes])
    rng = np.random.default_rng(rng_seed)
    draws = [stats([rng.integers(0, n, n) for n in sizes]) for _ in range(boot)]
    return {
        key: {
            "points" if key != "share_attributable_to_cadence" else "share": value,
            "ci95": [
                float(np.nanpercentile([d[key] for d in draws], 2.5)),
                float(np.nanpercentile([d[key] for d in draws], 97.5)),
            ],
        }
        for key, value in point.items()
    }


def primary_verdict(ci95, direction_seeds):
    if ci95[1] < -MARGIN_POINTS and direction_seeds >= 4:
        return "credited"
    if ci95[0] > -MARGIN_POINTS:
        return "refuted"
    return "inconclusive"


def score(evals, gaits):
    per_seed = {}
    for seed in SEEDS:
        policies = evals[seed]["policies"]
        row = {"transfer": {}, "gait": {}, "forced_lift": {}}
        for cond in REPORTED_TRANSFER:
            s = {p: policies[p]["transfer"][cond]["summary"] for p in POLICIES}
            row["transfer"][cond] = {
                **{f"{p}_falls": s[p]["falls"] for p in POLICIES},
                **{f"{p}_ci95": s[p]["fall_ci95"] for p in POLICIES},
                **{f"{p}_displacement": s[p]["forward_displacement"] for p in POLICIES},
                **{f"{p}_return": s[p]["return"] for p in POLICIES},
                "v16_below_control": below(s["v16"], s[CONTROL]),
                "control_below_v14": below(s[CONTROL], s["v14"]),
            }
        for cond in ("flat", "push_180"):
            row["gait"][cond] = {
                p: gait_summary(gaits[seed]["policies"][p]["conditions"][cond])
                for p in POLICIES
            }
        for dose in policies["v14"]["forced_lift"]:
            row["forced_lift"][dose] = {
                f"{p}_falls": policies[p]["forced_lift"][dose]["summary"]["falls"]
                for p in POLICIES
            }
        p180 = row["transfer"]["push_180"]
        row["gate_control_cadence_ok"] = (
            row["gait"]["flat"][CONTROL]["cadence_hz"] <= GATE_MAX_CADENCE_HZ
        )
        row["v16_fewer_push_falls_than_control"] = (
            p180["v16_falls"] < p180[f"{CONTROL}_falls"]
        )
        per_seed[seed] = row

    gate = sum(r["gate_control_cadence_ok"] for r in per_seed.values())
    direction = sum(r["v16_fewer_push_falls_than_control"] for r in per_seed.values())
    pooled = {cond: paired(evals, cond) for cond in ("push_180", "flat")}
    d = pooled["push_180"]["v16_minus_control"]
    gate_pass = gate >= 4
    return {
        "gate": {"control_seeds_at_or_below_4.5Hz": gate, "passes": gate_pass},
        "primary": {
            "v16_minus_control_points": d["points"],
            "ci95": d["ci95"],
            "seeds_v16_fewer_falls": direction,
            "verdict": primary_verdict(d["ci95"], direction) if gate_pass else "void",
        },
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
    problems = check_reproduction(evals, gaits)
    if problems:
        raise SystemExit("Reproduction check failed:\n" + "\n".join(problems))
    scored = score(evals, gaits)
    text = json.dumps(scored, indent=2) + "\n"
    if args.out:
        args.out.write_text(text)
    print(json.dumps({k: v for k, v in scored.items() if k != "per_seed"}, indent=2))
    for seed, row in scored["per_seed"].items():
        g = row["gait"]["flat"]
        cadence = "/".join(f"{g[p]['cadence_hz']:.2f}" for p in POLICIES)
        cells = [f"cadence v14/v16/ctl {cadence}"]
        for cond, v in row["transfer"].items():
            counts = "/".join(str(v[f"{p}_falls"]) for p in POLICIES)
            cells.append(f"{cond}: {counts}{'*' if v['v16_below_control'] else ''}")
        print(seed, " | ".join(cells))


if __name__ == "__main__":
    main()
