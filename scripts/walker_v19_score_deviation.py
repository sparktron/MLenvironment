"""Score the v19 test under the registered pairing deviation.

The frozen scorer (``walker_v19_score.py``, commit 2b88597) refuses to score
because two of 2,000 single-box replays fail the flat-arm pairing check. The
ledger entry "2026-12-06 — v19 scoring: pairing deviation registered before
scoring" explains why (a deterministic near-contact inside Bullet's collision
margin, before the first reported contact manifold) and fixes this treatment
before any score was computed:

- ``observed`` (the scored treatment): each of the two replays counts by its
  observed 3 cm outcome, as if matched.
- ``fail`` and ``succeed`` (bounds): both replays count as a non-success, or
  as a success.

The verdict is the primary verdict plus the adoption decision. If it is the
same under all three treatments it is reported; otherwise the result is
"unresolved". Only the single-box outcomes of exactly these two replays are
touched; any other unmatched replay, or a missing one, is refused.

Usage:
    PYTHONPATH=scripts python scripts/walker_v19_score_deviation.py \
        --dir docs/experiments/v19_obstacle_continuation_2026-12-05 \
        --out docs/experiments/v19_obstacle_continuation_2026-12-05/scores.json
"""

from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path

import walker_v19_score as scorer

# (seed, policy, episode seed) of the replays registered as unmatched.
DEVIATION = frozenset({(21, "v18", 6_021_195), (22, "v19", 6_022_004)})
TREATMENTS = ("observed", "fail", "succeed")


def unmatched(records):
    return {
        (seed, policy, r["episode_seed"])
        for seed, record in records.items()
        for policy, entry in record["policies"].items()
        for r in entry["box"]["records"]
        if not r["3cm"].get("approach_matched")
    }


def apply(records, treatment):
    """Return a copy with the registered replays treated as ``treatment``."""
    if treatment not in TREATMENTS:
        raise ValueError(f"unknown treatment {treatment}")
    found = unmatched(records)
    if found != DEVIATION:
        raise ValueError(
            f"unmatched replays {sorted(found)} != registered {sorted(DEVIATION)}"
        )
    out = copy.deepcopy(records)
    for seed, policy, episode_seed in DEVIATION:
        rows = out[seed]["policies"][policy]["box"]["records"]
        (row,) = [r for r in rows if r["episode_seed"] == episode_seed]
        arm = row["3cm"]
        arm["approach_matched"] = True
        arm["deviation"] = treatment
        if treatment == "fail":
            arm.update(cross_step=None, survived_60_after_crossing=None, fell=True)
        elif treatment == "succeed":
            arm.update(
                cross_step=arm["cross_step"] or arm["end_step"],
                survived_60_after_crossing=True,
                fell=False,
            )
    return out


def verdict_of(scored):
    return {"primary": scored["primary"]["verdict"], "adopt_v19": scored["adopt_v19"]}


def score_with_deviation(records, outputs=Path("outputs")):
    results = {}
    for treatment in TREATMENTS:
        treated = apply(records, treatment)
        problems = scorer.check_provenance(treated, outputs)
        if problems:
            raise SystemExit("Provenance check failed:\n" + "\n".join(problems))
        results[treatment] = scorer.score(treated)
    verdicts = {t: verdict_of(s) for t, s in results.items()}
    stable = all(v == verdicts["observed"] for v in verdicts.values())
    return {
        **results["observed"],
        "deviation": {
            "registered_unmatched": [list(k) for k in sorted(DEVIATION)],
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
    records = {
        s: scorer._load_json(args.dir / f"v19_seed_{s}.json.gz") for s in scorer.SEEDS
    }
    scored = score_with_deviation(records, args.outputs)
    if args.out:
        args.out.write_text(json.dumps(scored, indent=2) + "\n")
    print(json.dumps({k: v for k, v in scored.items() if k != "per_seed"}, indent=2))


if __name__ == "__main__":
    main()
