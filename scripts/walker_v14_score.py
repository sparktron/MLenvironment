"""Score the registered v14 hypotheses from walker_v14_evaluation.py outputs.

Rules are the 2026-11-20 pre-registration in docs/walker_learning_history.md.
"Improves" means v14's fall-rate Wilson 95% interval lies entirely below v9's.
Flat retention reads "within 10 points" one-sided: v14 may fall less than v9,
but no more than 10 percentage points more.
"""

import argparse
import gzip
import json
from pathlib import Path

SEEDS = range(21, 26)


def improves(v14, v9):
    return v14["fall_ci95"][1] < v9["fall_ci95"][0]


def verdict(count, holds_at, refuted_at):
    if count >= holds_at:
        return "holds"
    if count <= refuted_at:
        return "refuted"
    return "inconclusive"


def score(results):
    per_seed = {}
    for seed, data in results.items():
        v9, v14 = data["policies"]["v9"], data["policies"]["v14"]
        t9, t14 = v9["transfer"], v14["transfer"]
        row = {"transfer": {}, "forced_lift": {}}
        for name in t9:
            a, b = t9[name]["summary"], t14[name]["summary"]
            row["transfer"][name] = {
                "v9_falls": a["falls"],
                "v14_falls": b["falls"],
                "v9_ci95": a["fall_ci95"],
                "v14_ci95": b["fall_ci95"],
                "improves": improves(b, a),
                "v9_displacement": a["forward_displacement"],
                "v14_displacement": b["forward_displacement"],
                "v9_return": a["return"],
                "v14_return": b["return"],
                "v9_push_survival": a["push_survival_counts"],
                "v14_push_survival": b["push_survival_counts"],
                "v9_push_count": a["push_count"],
                "v14_push_count": b["push_count"],
            }
        for dose in v9["forced_lift"]:
            a = v9["forced_lift"][dose]["summary"]
            b = v14["forced_lift"][dose]["summary"]
            row["forced_lift"][dose] = {
                "v9_falls": a["falls"],
                "v14_falls": b["falls"],
                "v9_ci95": a["fall_ci95"],
                "v14_ci95": b["fall_ci95"],
                "improves": improves(b, a),
                "v9_clearance_mm": a["clearance_mm"],
                "v14_clearance_mm": b["clearance_mm"],
            }
        n = data["episodes_per_condition"]
        flat = row["transfer"]["flat"]
        row["flat_falls_ok"] = (flat["v14_falls"] - flat["v9_falls"]) * 100 / n <= 10
        row["flat_displacement_ok"] = (
            flat["v14_displacement"] >= 0.9 * flat["v9_displacement"]
        )
        per_seed[seed] = row

    def count(key):
        return sum(r["transfer"][key]["improves"] for r in per_seed.values())

    push, strong, timing = count("push_180"), count("push_strong"), count("push_timing")
    lift = sum(r["forced_lift"]["0.4"]["improves"] for r in per_seed.values())
    falls_ok = sum(r["flat_falls_ok"] for r in per_seed.values())
    disp_ok = sum(r["flat_displacement_ok"] for r in per_seed.values())
    if strong >= 3 and timing >= 3:
        general = "holds"
    elif strong <= 1 or timing <= 1:
        general = "refuted"
    else:
        general = "inconclusive"
    hypotheses = {
        "H-push": {"improved": push, "verdict": verdict(push, 4, 1)},
        "H-general": {
            "push_strong_improved": strong,
            "push_timing_improved": timing,
            "verdict": general,
        },
        "H-cost": {
            "flat_falls_within_10pts": falls_ok,
            "flat_displacement_within_10pct": disp_ok,
            "verdict": "holds" if falls_ok >= 4 and disp_ok >= 4 else "refuted",
        },
        "H-balance": {"improved": lift, "verdict": verdict(lift, 3, 1)},
    }
    return {"hypotheses": hypotheses, "per_seed": per_seed}


def load(directory, seed):
    path = directory / f"seed_{seed}.json"
    if path.exists():
        return json.loads(path.read_text())
    with gzip.open(path.with_suffix(".json.gz"), "rt") as handle:
        return json.load(handle)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dir", type=Path, required=True)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    results = {str(s): load(args.dir, s) for s in SEEDS}
    scored = score(results)
    text = json.dumps(scored, indent=2) + "\n"
    if args.out:
        args.out.write_text(text)
    print(json.dumps(scored["hypotheses"], indent=2))
    for seed, row in scored["per_seed"].items():
        cells = [
            f"{k}: {v['v9_falls']}->{v['v14_falls']}{'*' if v['improves'] else ''}"
            for k, v in row["transfer"].items()
        ]
        lift = row["forced_lift"]["0.4"]
        cells.append(
            f"lift0.4: {lift['v9_falls']}->{lift['v14_falls']}"
            f"{'*' if lift['improves'] else ''}"
        )
        print(seed, " | ".join(cells))


if __name__ == "__main__":
    main()
