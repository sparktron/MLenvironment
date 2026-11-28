"""Compare v9's registered returns with a re-run scored at the ramp's end target.

Before 2026-11-27 the evaluation env scored ramped configs (v9 included) at the
ramp *start* (0.15 m/s). The fix scores them at the ramp end (1.0 m/s). The
target is not in the observation, so the re-run must reproduce every episode's
length, fall flag and displacement exactly; only returns may change. This
script checks that and writes the corrected comparison.

Inputs:
  --registered  the registered v14 evaluation (v9 and v14 rows, pre-fix)
  --rescored    v9-only re-runs of the same script (``v14eval_v9_seed_<s>.json``)
                and forced-lift re-runs (``forced_lift_seed_<s>.json``)
  --forced-lift the 2026-11-18 forced-lift outputs (pre-fix summaries)
"""

import argparse
import gzip
import json
from pathlib import Path

import numpy as np

SEEDS = (21, 22, 23, 24, 25)
LIFT_THRESHOLD_MM = 3.0
INVARIANT_ROW_KEYS = (
    "episode_seed",
    "steps",
    "fell",
    "forward_displacement",
    "push_steps",
)
INVARIANT_LIFT_KEYS = ("swings", "clearance_mm", "falls", "episodes", "steps_mean")


def load(path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt") as handle:
        return json.load(handle)


def paired_delta(new, old, boot=2000):
    diff = np.asarray(new) - np.asarray(old)
    rng = np.random.default_rng(0)
    means = [diff[rng.integers(0, len(diff), len(diff))].mean() for _ in range(boot)]
    return float(diff.mean()), [
        float(np.percentile(means, 2.5)),
        float(np.percentile(means, 97.5)),
    ]


def check_rows(old_rows, new_rows):
    mismatches = 0
    for old, new in zip(old_rows, new_rows, strict=True):
        for key in INVARIANT_ROW_KEYS:
            a, b = old[key], new[key]
            same = abs(a - b) <= 1e-9 if isinstance(a, float) else a == b
            mismatches += not same
    return mismatches


def transfer_comparison(registered_dir, rescored_dir):
    out = {}
    for seed in SEEDS:
        reg = load(registered_dir / f"seed_{seed}.json.gz")["policies"]
        new = load(rescored_dir / f"v14eval_v9_seed_{seed}.json.gz")["policies"]["v9"]
        seed_out = {"transfer": {}, "forced_lift_0.4": {}}
        for name, cell in new["transfer"].items():
            old_rows = reg["v9"]["transfer"][name]["rows"]
            v14_rows = reg["v14"]["transfer"][name]["rows"]
            new_rows = cell["rows"]
            delta, ci = paired_delta(
                [r["return"] for r in v14_rows], [r["return"] for r in new_rows]
            )
            old_delta, _ = paired_delta(
                [r["return"] for r in v14_rows], [r["return"] for r in old_rows]
            )
            seed_out["transfer"][name] = {
                "invariant_mismatches": check_rows(old_rows, new_rows),
                "v9_return_registered": float(np.mean([r["return"] for r in old_rows])),
                "v9_return_rescored": float(np.mean([r["return"] for r in new_rows])),
                "v14_return": float(np.mean([r["return"] for r in v14_rows])),
                "v14_minus_v9_registered": old_delta,
                "v14_minus_v9": delta,
                "v14_minus_v9_ci95": ci,
            }
        lift_old = reg["v9"]["forced_lift"]["0.4"]["summary"]
        lift_new = new["forced_lift"]["0.4"]["summary"]
        seed_out["forced_lift_0.4"] = {
            "invariant_mismatches": sum(
                lift_old[k] != lift_new[k]
                for k in ("swings", "clearance_mm", "falls", "steps_mean")
            ),
            "return_diff_registered": lift_old["return_diff_vs_0"],
            "return_diff_rescored": lift_new["return_diff_vs_0"],
            "return_diff_ci95_rescored": lift_new["return_diff_ci95"],
        }
        out[str(seed)] = seed_out
    return out


def _significant_seeds(per_seed, key):
    up = sum(cell[f"{key}_ci95"][0] > 0 for cell in per_seed.values())
    down = sum(cell[f"{key}_ci95"][1] < 0 for cell in per_seed.values())
    return {"up": up, "down": down}


def retrain_comparison(registered_dir, rescored_dir):
    """Pool v9 (1 m/s), v14 and the from-scratch v10 / low-velocity retrains.

    Every policy ran the same episode seeds per condition, so per-seed
    differences are paired. Returns use each config's own reward; falls and
    displacement are reward-free.
    """
    policies = {}
    for seed in SEEDS:
        reg = load(registered_dir / f"seed_{seed}.json.gz")["policies"]
        v9 = load(rescored_dir / f"v14eval_v9_seed_{seed}.json.gz")["policies"]["v9"]
        retrain = load(rescored_dir / f"v14eval_retrain_seed_{seed}.json.gz")
        sources = {"v9": v9, "v14": reg["v14"], **retrain["policies"]}
        for key, result in sources.items():
            policies.setdefault(key, {})[seed] = result
    out = {}
    for name in policies["v9"][SEEDS[0]]["transfer"]:
        cond = {"pooled": {}, "paired": {}}
        rows = {
            key: {s: by_seed[s]["transfer"][name]["rows"] for s in SEEDS}
            for key, by_seed in policies.items()
        }
        for key, by_seed in rows.items():
            pooled = [r for s in SEEDS for r in by_seed[s]]
            cond["pooled"][key] = {
                "return": float(np.mean([r["return"] for r in pooled])),
                "fall_rate": float(np.mean([r["fell"] for r in pooled])),
                "forward_displacement": float(
                    np.mean([r["forward_displacement"] for r in pooled])
                ),
                "falls_per_seed": [sum(r["fell"] for r in by_seed[s]) for s in SEEDS],
            }
        for key in ("v10", "lowvel"):
            for ref in ("v9", "v14"):
                per_seed = {}
                for s in SEEDS:
                    new, old = rows[key][s], rows[ref][s]
                    assert [r["episode_seed"] for r in new] == [
                        r["episode_seed"] for r in old
                    ], "episodes are not paired"
                    cell = {}
                    for metric in ("return", "forward_displacement"):
                        delta, ci = paired_delta(
                            [r[metric] for r in new], [r[metric] for r in old]
                        )
                        cell[metric], cell[f"{metric}_ci95"] = delta, ci
                    per_seed[str(s)] = cell
                cond["paired"][f"{key}_minus_{ref}"] = {
                    "per_seed": per_seed,
                    "return_seeds": _significant_seeds(per_seed, "return"),
                    "displacement_seeds": _significant_seeds(
                        per_seed, "forward_displacement"
                    ),
                }
        out[name] = cond
    lift = {
        key: {
            str(s): {
                k: by_seed[s]["forced_lift"]["0.4"]["summary"][k]
                for k in (
                    "clearance_mm",
                    "falls",
                    "return_diff_vs_0",
                    "return_diff_ci95",
                )
            }
            for s in SEEDS
        }
        for key, by_seed in policies.items()
    }
    return {"transfer": out, "forced_lift_0.4": lift}


def forced_lift_comparison(old_dir, rescored_dir):
    out, verdicts = {}, {"a": [], "b": [], "c": []}
    for seed in SEEDS:
        old = load(old_dir / f"seed_{seed}.json")
        new = load(rescored_dir / f"forced_lift_seed_{seed}.json")
        base_clr = new["0.0"]["clearance_mm"]
        test_dose = next(
            (d for d in new if new[d]["clearance_mm"] - base_clr >= LIFT_THRESHOLD_MM),
            None,
        )
        mismatches = sum(
            old[d][k] != new[d][k] for d in new for k in INVARIANT_LIFT_KEYS
        )
        row = {"invariant_mismatches": mismatches, "test_dose": test_dose, "doses": {}}
        for dose in new:
            row["doses"][dose] = {
                "return_diff_registered": old[dose]["return_diff_vs_0"],
                "return_diff_ci95_registered": old[dose]["return_diff_ci95"],
                "return_diff_rescored": new[dose]["return_diff_vs_0"],
                "return_diff_ci95_rescored": new[dose]["return_diff_ci95"],
            }
        if test_dose is None:
            verdicts["c"].append(seed)
        else:
            cell, base = new[test_dose], new["0.0"]
            fall_above = cell["fall_ci95"][0] > base["fall_ci95"][1]
            return_below = cell["return_diff_ci95"][1] < 0
            if return_below or fall_above:
                verdicts["a"].append(seed)
            else:
                verdicts["b"].append(seed)
            row["return_interval_below_0"] = return_below
            row["fall_interval_above_dose0"] = fall_above
        out[str(seed)] = row
    return {"seeds": out, "verdict_seeds": verdicts}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--registered", type=Path, default=Path("docs/experiments/v14_push_2026-11-27")
    )
    ap.add_argument(
        "--rescored",
        type=Path,
        default=Path("docs/experiments/ramp_end_rescore_2026-11-27"),
    )
    ap.add_argument(
        "--forced-lift",
        type=Path,
        default=Path(
            "docs/experiments/ramp_end_rescore_2026-11-27/forced_lift_2026-11-18"
        ),
    )
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument(
        "--retrain-out",
        type=Path,
        default=None,
        help="Also write the v9/v14/v10/low-velocity comparison here.",
    )
    args = ap.parse_args()
    result = {
        "v14_evaluation": transfer_comparison(args.registered, args.rescored),
        "forced_lift_2026_11_18": forced_lift_comparison(
            args.forced_lift, args.rescored
        ),
    }
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    if args.retrain_out:
        retrain = retrain_comparison(args.registered, args.rescored)
        args.retrain_out.write_text(json.dumps(retrain, indent=2) + "\n")
        for name, cond in retrain["transfer"].items():
            pooled = cond["pooled"]
            print(
                f"{name:15s}",
                "  ".join(
                    f"{k}: R{v['return']:.0f} F{100 * v['fall_rate']:.0f}% "
                    f"D{v['forward_displacement']:.1f}"
                    for k, v in pooled.items()
                ),
            )
    mismatches = sum(
        cell["invariant_mismatches"]
        for seed in result["v14_evaluation"].values()
        for cell in [*seed["transfer"].values(), seed["forced_lift_0.4"]]
    ) + sum(
        s["invariant_mismatches"]
        for s in result["forced_lift_2026_11_18"]["seeds"].values()
    )
    print("invariant mismatches:", mismatches)
    print(
        "forced-lift verdict seeds:", result["forced_lift_2026_11_18"]["verdict_seeds"]
    )


if __name__ == "__main__":
    main()
