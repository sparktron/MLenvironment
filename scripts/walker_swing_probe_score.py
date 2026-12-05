"""Score the registered held-out swing-perturbation probe (v18 vs v17 and v14).

Rules are the 2026-12-05 held-out swing-probe pre-registration in
docs/walker_learning_history.md. Statistics are fall rates in points, paired
by episode, pooled over 5 seeds x 200 fresh episodes per probe, with a 95%
bootstrap interval (2000 draws, rng seed 0) resampling episodes within each
seed (and, when pooling probes, within each seed and probe).

0. Validity: on ``trained`` (the in-distribution dose 0.4 pulse) the pooled
   v18 - v17 interval lies entirely below 0, reproducing the v18 result. If
   it does not, the probe is not measuring what v18 learned and the result
   is void.
1. Primary (generalisation), v18 - v17 pooled over the five held-out probes:
   holds when the interval lies entirely below -5 points and v18 falls less
   than v17 (summed over held-out probes) in at least 4/5 seeds; refuted
   when the interval lies entirely above -5 points; otherwise inconclusive.
2. Per probe (informs the reading): v18 generalises to a probe when its
   v18 - v17 interval lies entirely below 0.
3. Weakness flag: a held-out probe on which the pooled v18 - v14 interval lies
   entirely above +5 points is recorded as a known weakness of the adopted
   walker. The probe does not by itself revisit v18's adoption.

Inputs are ``probe_seed_<s>.json.gz`` from walker_swing_probe.py, run with
``--policies v14,v17,v18 --episodes 200 --episode-seed-base 5000000+1000*s``.
The scorer refuses to score unless the episode seeds, counts, probe
definitions and all three checkpoints match the registration.
"""

import argparse
import json
from pathlib import Path

import numpy as np
from walker_swing_probe import HELD_OUT, PROBES, probe_spec
from walker_v16_score import SEEDS, _load_json, below
from walker_v18_score import REGISTERED_CHECKPOINTS as _EARLIER

BASELINE, REFERENCE, CANDIDATE = "v14", "v17", "v18"
POLICIES = (BASELINE, REFERENCE, CANDIDATE)
EPISODES = 200
MARGIN_POINTS = 5.0
WEAKNESS_POINTS = 5.0
# First 16 hex digits of each final_model.zip SHA-256; v18 from the
# 2026-12-05 result entry.
REGISTERED_CHECKPOINTS = {
    **_EARLIER,
    "v18": (
        "89a96c67c4d44c6c",
        "f8a44ae7b8e749d9",
        "e35880d939ae35e5",
        "ba9e4c8c821ccbb8",
        "84c5b0b0b2091dd5",
    ),
}


def episode_seed_base(seed):
    """Fresh episodes, disjoint from every earlier registered block."""
    return 5_000_000 + 1000 * seed


def fell(records, seed, policy, probe):
    rows = records[seed]["policies"][policy]["probes"][probe]["rows"]
    return [r["episode_seed"] for r in rows], np.array([r["fell"] for r in rows], float)


def check_provenance(records):
    problems = []
    expected_specs = json.loads(json.dumps({n: probe_spec(n) for n in PROBES}))
    for i, seed in enumerate(SEEDS):
        record = records[seed]
        base = episode_seed_base(seed)
        if record.get("episode_seed_base") != base:
            problems.append(
                f"seed {seed}: episode base {record.get('episode_seed_base')} != {base}"
            )
        if record.get("episodes_per_condition") != EPISODES:
            problems.append(
                f"seed {seed}: {record.get('episodes_per_condition')} episodes "
                f"!= {EPISODES}"
            )
        if record.get("probes") != expected_specs:
            problems.append(f"seed {seed}: probe definitions differ")
        expected = list(range(base, base + EPISODES))
        for policy in POLICIES:
            entry = record["policies"].get(policy)
            if entry is None:
                problems.append(f"seed {seed}: {policy} missing")
                continue
            digest = entry["checkpoint_sha256"]
            if not digest.startswith(REGISTERED_CHECKPOINTS[policy][i]):
                problems.append(
                    f"seed {seed} {policy} checkpoint {digest[:16]} is not registered"
                )
            for probe in PROBES:
                if probe not in entry["probes"]:
                    problems.append(f"seed {seed} {policy}: probe {probe} missing")
                elif fell(records, seed, policy, probe)[0] != expected:
                    problems.append(f"seed {seed} {policy} {probe}: episode seeds")
    return problems


def paired_difference(
    records, probes, minuend, subtrahend, boot=2000, rng_seed=0, seeds=SEEDS
):
    """Pooled ``minuend - subtrahend`` in points; bootstrap within seed x probe."""
    strata = []
    for seed in seeds:
        for probe in probes:
            keys_a, a = fell(records, seed, minuend, probe)
            keys_b, b = fell(records, seed, subtrahend, probe)
            assert keys_a == keys_b, "episodes are not paired"
            strata.append(a - b)
    point = float(np.mean(np.concatenate(strata))) * 100
    rng = np.random.default_rng(rng_seed)
    draws = [
        float(
            np.mean(
                np.concatenate([d[rng.integers(0, len(d), len(d))] for d in strata])
            )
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


def score(records):
    per_seed = {}
    for seed in SEEDS:
        policies = records[seed]["policies"]
        row = {}
        for probe in PROBES:
            s = {p: policies[p]["probes"][probe]["summary"] for p in POLICIES}
            row[probe] = {
                **{f"{p}_falls": s[p]["falls"] for p in POLICIES},
                "v18_below_v17": below(s[CANDIDATE], s[REFERENCE]),
                "v18_above_v17": below(s[REFERENCE], s[CANDIDATE]),
                "v18_below_v14": below(s[CANDIDATE], s[BASELINE]),
                "v18_above_v14": below(s[BASELINE], s[CANDIDATE]),
            }
        held = {p: sum(row[h][f"{p}_falls"] for h in HELD_OUT) for p in POLICIES}
        row["held_out_falls"] = held
        row["v18_fewer_held_out_falls_than_v17"] = held[CANDIDATE] < held[REFERENCE]
        per_seed[seed] = row

    vs_v17 = {
        probe: paired_difference(records, [probe], CANDIDATE, REFERENCE)
        for probe in PROBES
    }
    vs_v14 = {
        probe: paired_difference(records, [probe], CANDIDATE, BASELINE)
        for probe in PROBES
    }
    v17_vs_v14 = {
        probe: paired_difference(records, [probe], REFERENCE, BASELINE)
        for probe in PROBES
    }
    pooled = paired_difference(records, HELD_OUT, CANDIDATE, REFERENCE)
    pooled_v14 = paired_difference(records, HELD_OUT, CANDIDATE, BASELINE)
    direction = sum(r["v18_fewer_held_out_falls_than_v17"] for r in per_seed.values())
    valid = vs_v17["trained"]["ci95"][1] < 0.0
    generalises = [p for p in HELD_OUT if vs_v17[p]["ci95"][1] < 0.0]
    weaknesses = [p for p in HELD_OUT if vs_v14[p]["ci95"][0] > WEAKNESS_POINTS]
    return {
        "validity": {
            "trained_v18_minus_v17": vs_v17["trained"],
            "valid": valid,
        },
        "primary": {
            "held_out_v18_minus_v17_points": pooled["points"],
            "ci95": pooled["ci95"],
            "seeds_v18_fewer_falls": direction,
            "verdict": primary_verdict(pooled["ci95"], direction) if valid else "void",
        },
        "per_probe": {
            "generalises": generalises,
            "does_not_generalise": [p for p in HELD_OUT if p not in generalises],
        },
        "weakness_flags": weaknesses,
        "reported": {
            "held_out_v18_minus_v14": pooled_v14,
            "v18_minus_v17": vs_v17,
            "v18_minus_v14": vs_v14,
            "v17_minus_v14": v17_vs_v14,
        },
        "per_seed": per_seed,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dir", type=Path, required=True)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    records = {
        seed: _load_json(args.dir / f"probe_seed_{seed}.json.gz") for seed in SEEDS
    }
    problems = check_provenance(records)
    if problems:
        raise SystemExit("Provenance check failed:\n" + "\n".join(problems))
    scored = score(records)
    text = json.dumps(scored, indent=2) + "\n"
    if args.out:
        args.out.write_text(text)
    print(json.dumps({k: v for k, v in scored.items() if k != "per_seed"}, indent=2))
    for seed, row in scored["per_seed"].items():
        cells = []
        for probe in PROBES:
            v = row[probe]
            counts = "/".join(str(v[f"{p}_falls"]) for p in POLICIES)
            mark = "*" if v["v18_below_v17"] else "!" if v["v18_above_v17"] else ""
            cells.append(f"{probe}: {counts}{mark}")
        print(seed, "v14/v17/v18 |", " | ".join(cells))


if __name__ == "__main__":
    main()
