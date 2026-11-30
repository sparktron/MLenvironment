"""Score the registered v16 cadence-shaping test against frozen v14.

Rules are the 2026-11-29 pre-registration in docs/walker_learning_history.md:

1. Gate: v16's mean flat cadence >= 5.5 Hz in at least 4/5 seeds, else void.
2. Primary: a seed is a win when v16's push_180 Wilson 95% fall interval lies
   entirely below frozen v14's. 4-5 wins holds, 0-1 refuted, else inconclusive.
3. Retention (flat): no more than 10 points more falls than v14 and
   displacement at least 90% of v14's, in at least 4/5 seeds.
4. Adopt v16 only if the gate passes, the primary holds and retention passes.

Inputs are ``eval_seed_<s>.json[.gz]`` (walker_v14_evaluation.py) and
``gait_seed_<s>.json.gz`` (walker_gait_speed.py), both run with
``--policies v14,v16``. Frozen v14 must reproduce its registered 2026-11-27
fall counts; the scorer refuses to score otherwise.
"""

import argparse
import gzip
import json
from pathlib import Path

import numpy as np
from walker_gait_speed import gait_summary

SEEDS = (21, 22, 23, 24, 25)
GATE_CADENCE_HZ = 5.5
# Frozen v14's registered counts (2026-11-27 result entry), 100 episodes each.
REGISTERED_V14_FALLS = {
    "push_180": (26, 27, 21, 29, 28),
    "flat": (12, 5, 6, 8, 3),
}
REPORTED_TRANSFER = (
    "push_180",
    "push_strong",
    "push_timing",
    "flat",
    "uneven",
    "obstacles_2cm",
    "obstacles_3cm",
    "obstacles_10cm",
)


def verdict(count, holds_at=4, refuted_at=1):
    if count >= holds_at:
        return "holds"
    if count <= refuted_at:
        return "refuted"
    return "inconclusive"


def below(a, b):
    """True when interval ``a`` lies entirely below interval ``b``."""
    return a["fall_ci95"][1] < b["fall_ci95"][0]


def _load_json(path):
    """Read ``path``, or ``path.gz`` when ``path`` is missing; gzip by suffix."""
    if not path.exists() and path.suffix != ".gz":
        path = Path(f"{path}.gz")
    if path.suffix == ".gz":
        with gzip.open(path, "rt") as handle:
            return json.load(handle)
    return json.loads(path.read_text())


def load(directory, seed):
    return (
        _load_json(directory / f"eval_seed_{seed}.json"),
        _load_json(directory / f"gait_seed_{seed}.json.gz"),
    )


def check_reproduction(evals, gaits):
    """Frozen v14 must match its registered counts; recorders must agree."""
    problems = []
    for i, seed in enumerate(SEEDS):
        t14 = evals[seed]["policies"]["v14"]["transfer"]
        for cond, counts in REGISTERED_V14_FALLS.items():
            got = t14[cond]["summary"]["falls"]
            if got != counts[i]:
                problems.append(f"seed {seed} v14 {cond}: {got} != {counts[i]}")
        for policy in ("v14", "v16"):
            for cond in ("flat", "push_180"):
                a = sum(
                    r["fell"]
                    for r in evals[seed]["policies"][policy]["transfer"][cond]["rows"]
                )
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
    """Pooled v16 - v14 fall rate (points), bootstrap over episodes within seed."""
    diffs = []
    for seed in SEEDS:
        a = evals[seed]["policies"]["v14"]["transfer"][condition]["rows"]
        b = evals[seed]["policies"]["v16"]["transfer"][condition]["rows"]
        assert [r["episode_seed"] for r in a] == [r["episode_seed"] for r in b]
        diffs.append(np.array([rb["fell"] - ra["fell"] for ra, rb in zip(a, b)], float))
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


def per_push_survival(summary, window="60"):
    n = summary["push_count"]
    return summary["push_survival_counts"][window] / n if n else float("nan")


def score(evals, gaits):
    per_seed = {}
    for seed in SEEDS:
        e14, e16 = evals[seed]["policies"]["v14"], evals[seed]["policies"]["v16"]
        n = evals[seed]["episodes_per_condition"]
        row = {"transfer": {}, "gait": {}, "forced_lift": {}}
        for cond in REPORTED_TRANSFER:
            a, b = e14["transfer"][cond]["summary"], e16["transfer"][cond]["summary"]
            row["transfer"][cond] = {
                "v14_falls": a["falls"],
                "v16_falls": b["falls"],
                "v14_ci95": a["fall_ci95"],
                "v16_ci95": b["fall_ci95"],
                "v16_below_v14": below(b, a),
                "v14_displacement": a["forward_displacement"],
                "v16_displacement": b["forward_displacement"],
                "v14_return": a["return"],
                "v16_return": b["return"],
                "v14_per_push_survival_60": per_push_survival(a),
                "v16_per_push_survival_60": per_push_survival(b),
            }
        for cond in ("flat", "push_180"):
            row["gait"][cond] = {
                policy: gait_summary(
                    gaits[seed]["policies"][policy]["conditions"][cond]
                )
                for policy in ("v14", "v16")
            }
        for dose in e14["forced_lift"]:
            a = e14["forced_lift"][dose]["summary"]
            b = e16["forced_lift"][dose]["summary"]
            row["forced_lift"][dose] = {
                "v14_falls": a["falls"],
                "v16_falls": b["falls"],
            }
        flat = row["transfer"]["flat"]
        row["gate_cadence_ok"] = (
            row["gait"]["flat"]["v16"]["cadence_hz"] >= GATE_CADENCE_HZ
        )
        row["primary_win"] = row["transfer"]["push_180"]["v16_below_v14"]
        row["flat_falls_ok"] = (flat["v16_falls"] - flat["v14_falls"]) * 100 / n <= 10
        row["flat_displacement_ok"] = (
            flat["v16_displacement"] >= 0.9 * flat["v14_displacement"]
        )
        per_seed[seed] = row

    gate = sum(r["gate_cadence_ok"] for r in per_seed.values())
    wins = sum(r["primary_win"] for r in per_seed.values())
    falls_ok = sum(r["flat_falls_ok"] for r in per_seed.values())
    disp_ok = sum(r["flat_displacement_ok"] for r in per_seed.values())
    gate_pass = gate >= 4
    retention = falls_ok >= 4 and disp_ok >= 4
    primary = verdict(wins) if gate_pass else "void"
    return {
        "gate": {"seeds_at_or_above_5.5Hz": gate, "passes": gate_pass},
        "primary": {"wins": wins, "verdict": primary},
        "retention": {
            "flat_falls_within_10pts": falls_ok,
            "flat_displacement_at_least_90pct": disp_ok,
            "passes": retention,
        },
        "adopt_v16": gate_pass and primary == "holds" and retention,
        "reported": {
            "pooled_paired_fall_difference": {
                cond: paired_difference(evals, cond) for cond in ("push_180", "flat")
            },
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
        cells = [
            f"cadence {g['v14']['cadence_hz']:.2f}->{g['v16']['cadence_hz']:.2f}",
            *(
                f"{k}: {v['v14_falls']}->{v['v16_falls']}{'*' if v['v16_below_v14'] else ''}"
                for k, v in row["transfer"].items()
            ),
        ]
        print(seed, " | ".join(cells))


if __name__ == "__main__":
    main()
