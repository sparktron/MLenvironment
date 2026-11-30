"""Record per-step forward velocity, touchdowns and pushes for one seed.

Tests the 2026-11-28 slower-gait pre-registration (H-slow) in
``docs/walker_learning_history.md``. Each policy runs the same stochastic
episode seeds (``seed..seed+episodes-1``) as the registered v14 evaluation, so
episodes are paired across policies. Per episode it stores the per-step
``lin_vel_x`` trace, the step indices of debounced touchdowns (either foot),
the push steps and the fall flag. ``--analyse`` reduces the per-seed files
into the pre-registered P1-P3 statistics; ``--analyse --cadence`` runs the
follow-up H-cadence test on the same records.
"""

import argparse
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np
from stable_baselines3.common.utils import set_random_seed
from walker_v14_evaluation import CONFIGS, TERRAINS

from rl_framework.core.config.config import (
    DEFAULT_CONFIG_DIR,
    load_config,
    to_container,
)
from rl_framework.physics.locomotion.analysis import walker_diagnostics as wd

CONDITIONS = ("flat", "push_180")
POLICIES = ("lowvel", "v9", "v10", "v14")
SEEDS = (21, 22, 23, 24, 25)
CONTROL_HZ = 60.0
STEADY_START = 120
PRE_FALL_DROP = 30
PRE_PUSH_WINDOW = 30
SURVIVAL_WINDOW = 60
QUANTILES = 5
MIN_BIN_COUNT = 10
MIN_OVERLAP = 0.2


def record_episodes(env, model, seed, episodes):
    env.env_method("set_episode_seed_base", seed)
    obs = env.reset()
    rows, vel, touchdowns, pushes = [], [], [], []
    while len(rows) < episodes:
        action, _ = model.predict(obs, deterministic=False)
        obs, _, done, infos = env.step(action)
        info = infos[0]
        step = len(vel)
        vel.append(round(float(info["lin_vel_x"]), 5))
        if info["right_foot_touchdown"] or info["left_foot_touchdown"]:
            touchdowns.append(step)
        if info.get("push_applied", False):
            pushes.append(step)
        if not done[0]:
            continue
        rows.append(
            {
                "episode_seed": seed + len(rows),
                "steps": len(vel),
                "fell": info["termination_reason"] != "time_limit",
                "lin_vel_x": vel,
                "touchdown_steps": touchdowns,
                "push_steps": pushes,
            }
        )
        vel, touchdowns, pushes = [], [], []
    return rows


def evaluate(config_name, seed, episodes, episode_base=None):
    """Record ``seed``'s checkpoint on episodes ``first..first+episodes-1``.

    ``episode_base`` defaults to the training seed (all runs before the
    2026-11-30 adoption test).
    """
    first = seed if episode_base is None else episode_base
    cfg = to_container(load_config(config_name, str(DEFAULT_CONFIG_DIR)))
    cfg["seed"] = cfg["environment"]["seed"] = seed
    cfg.setdefault("evaluation", {})["workers"] = 1
    path = Path("outputs") / config_name / f"seed_{seed}/checkpoints/final_model.zip"
    model = wd._model_class(cfg).load(str(path), device="cpu")
    result = {
        "config": config_name,
        "checkpoint_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "conditions": {},
    }
    for name in CONDITIONS:
        cfg["environment"]["terrain"] = TERRAINS[name]
        set_random_seed(first, using_cuda=False)
        env = wd._evaluation_env(cfg, path, 1)
        try:
            result["conditions"][name] = record_episodes(env, model, first, episodes)
        finally:
            env.close()
        print(config_name, seed, name, "done", flush=True)
    return result


# --- analysis -------------------------------------------------------------


def steady_window(row):
    end = row["steps"] - (PRE_FALL_DROP if row["fell"] else 0)
    return STEADY_START, end


def episode_gait(row):
    """Steady velocity (m/s) and cadence (touchdowns/s), or None if too short."""
    start, end = steady_window(row)
    if end - start < CONTROL_HZ:
        return None
    vel = float(np.mean(row["lin_vel_x"][start:end]))
    count = sum(start <= t < end for t in row["touchdown_steps"])
    cadence = count * CONTROL_HZ / (end - start)
    return {"velocity": vel, "cadence": cadence}


def push_events(row):
    out = []
    for push in row["push_steps"]:
        if push < PRE_PUSH_WINDOW:
            continue
        pre = float(np.mean(row["lin_vel_x"][push - PRE_PUSH_WINDOW : push]))
        fell_soon = row["fell"] and row["steps"] - 1 - push < SURVIVAL_WINDOW
        out.append({"pre_velocity": pre, "survived": not fell_soon})
    return out


def gait_summary(rows):
    gaits = [g for g in map(episode_gait, rows) if g is not None]
    vel = float(np.mean([g["velocity"] for g in gaits]))
    cad = float(np.mean([g["cadence"] for g in gaits]))
    return {
        "episodes_used": len(gaits),
        "steady_velocity": vel,
        "cadence_hz": cad,
        "step_length_m": vel / cad if cad > 0 else float("nan"),
    }


def point_biserial(events):
    x = np.array([e["pre_velocity"] for e in events])
    y = np.array([e["survived"] for e in events], dtype=float)
    if len(x) < 3 or x.std() == 0 or y.std() == 0:
        return None
    return float(np.corrcoef(x, y)[0, 1])


def matched_difference(a_eps, b_eps):
    """Bin-weighted survival difference a - b over pooled pre-push quintiles.

    ``a_eps``/``b_eps`` are lists of per-episode push-event lists (clusters).
    Returns (matched, raw, overlap_fraction) or None when no bin is shared.
    """
    a = [e for ep in a_eps for e in ep]
    b = [e for ep in b_eps for e in ep]
    if not a or not b:
        return None
    pooled = np.array([e["pre_velocity"] for e in a + b])
    edges = np.quantile(pooled, np.linspace(0, 1, QUANTILES + 1))[1:-1]

    def bins(events):
        idx = np.searchsorted(edges, [e["pre_velocity"] for e in events])
        surv = np.array([e["survived"] for e in events], dtype=float)
        return [(surv[idx == k].sum(), (idx == k).sum()) for k in range(QUANTILES)]

    ab, bb = bins(a), bins(b)
    num = den = shared = 0.0
    for (sa, na), (sb, nb) in zip(ab, bb, strict=True):
        if na >= MIN_BIN_COUNT and nb >= MIN_BIN_COUNT:
            weight = min(na, nb)
            num += weight * (sa / na - sb / nb)
            den += weight
            shared += na + nb
    raw = float(
        np.mean([e["survived"] for e in a]) - np.mean([e["survived"] for e in b])
    )
    if den == 0:
        return None, raw, 0.0
    return float(num / den), raw, float(shared / (len(a) + len(b)))


def pooled_matched(pairs, boot, rng):
    """Pool per-seed (a_eps, b_eps) clusters; bootstrap episodes within seed."""

    def estimate(sample):
        matched, raw, overlap, weights = [], [], [], []
        for a_eps, b_eps in sample:
            res = matched_difference(a_eps, b_eps)
            if res is None:
                continue
            m, r, o = res
            n = sum(map(len, a_eps)) + sum(map(len, b_eps))
            raw.append((r, n))
            overlap.append((o, n))
            if m is not None:
                matched.append((m, n))
            weights.append(n)

        def wmean(pairs_):
            if not pairs_:
                return None
            vals, ws = zip(*pairs_, strict=True)
            return float(np.average(vals, weights=ws))

        return wmean(matched), wmean(raw), wmean(overlap)

    point = estimate(pairs)
    draws = []
    for _ in range(boot):
        sample = []
        for a_eps, b_eps in pairs:
            ia = rng.integers(0, len(a_eps), len(a_eps))
            ib = rng.integers(0, len(b_eps), len(b_eps))
            sample.append(([a_eps[i] for i in ia], [b_eps[i] for i in ib]))
        m, _, _ = estimate(sample)
        if m is not None:
            draws.append(m)
    ci = (
        [float(np.percentile(draws, 2.5)), float(np.percentile(draws, 97.5))]
        if draws
        else None
    )
    return {
        "matched": point[0],
        "raw": point[1],
        "overlap": point[2],
        "matched_ci95": ci,
    }


def analyse(in_dir, boot=2000):
    data = {}
    for seed in SEEDS:
        path = in_dir / f"gait_speed_seed_{seed}.json.gz"
        with gzip.open(path, "rt") as handle:
            data[seed] = json.load(handle)["policies"]
    out = {"per_seed": {}, "p1": {}, "p2": {}, "p3": {}}
    events = {p: {} for p in POLICIES}
    for seed in SEEDS:
        cell = {}
        for policy in POLICIES:
            conds = data[seed][policy]["conditions"]
            for name in CONDITIONS:
                rows = conds[name]
                summary = gait_summary(rows)
                summary["falls"] = sum(r["fell"] for r in rows)
                if name == "push_180":
                    eps = [push_events(r) for r in rows]
                    flat = [e for ep in eps for e in ep]
                    events[policy][seed] = eps
                    summary["pushes"] = len(flat)
                    summary["push_survival"] = float(
                        np.mean([e["survived"] for e in flat])
                    )
                    summary["pre_push_velocity"] = float(
                        np.mean([e["pre_velocity"] for e in flat])
                    )
                    summary["survival_velocity_r"] = point_biserial(flat)
                cell.setdefault(policy, {})[name] = summary
        out["per_seed"][str(seed)] = cell
    for ref in ("v9", "v10", "v14"):
        slower = {}
        for metric, cond in (
            ("steady_velocity", "flat"),
            ("pre_push_velocity", "push_180"),
        ):
            wins = sum(
                out["per_seed"][str(s)]["lowvel"][cond][metric]
                < out["per_seed"][str(s)][ref][cond][metric]
                for s in SEEDS
            )
            slower[f"{cond}_{metric}_seeds_slower"] = wins
        out["p1"][ref] = slower
    out["p1"]["holds"] = all(
        v >= 4 for ref in ("v9", "v10", "v14") for v in out["p1"][ref].values()
    )
    for policy in POLICIES:
        rs = [
            out["per_seed"][str(s)][policy]["push_180"]["survival_velocity_r"]
            for s in SEEDS
        ]
        out["p2"][policy] = {
            "r_per_seed": rs,
            "negative_seeds": sum(r is not None and r < 0 for r in rs),
        }
    rng = np.random.default_rng(0)
    for ref in ("v9", "v10", "v14"):
        pairs = [(events["lowvel"][s], events[ref][s]) for s in SEEDS]
        res = pooled_matched(pairs, boot, rng)
        res["testable"] = res["overlap"] is not None and res["overlap"] >= MIN_OVERLAP
        out["p3"][f"lowvel_minus_{ref}"] = res
    verdict = "inconclusive"
    refs = ("v9", "v10")
    p3 = {r: out["p3"][f"lowvel_minus_{r}"] for r in refs}
    if not out["p1"]["holds"] or any(
        p3[r]["testable"]
        and p3[r]["matched"] is not None
        and p3[r]["matched_ci95"] is not None
        and p3[r]["raw"] > 0
        and p3[r]["matched"] >= 0.5 * p3[r]["raw"]
        and p3[r]["matched_ci95"][0] > 0
        for r in refs
    ):
        verdict = "refuted"
    elif all(
        out["p2"][r]["negative_seeds"] >= 4
        and p3[r]["testable"]
        and p3[r]["matched"] is not None
        and p3[r]["matched"] < 0.5 * p3[r]["raw"]
        and p3[r]["matched_ci95"][0] <= 0 <= p3[r]["matched_ci95"][1]
        for r in refs
    ):
        verdict = "holds"
    elif not all(p3[r]["testable"] for r in refs):
        verdict = "untestable (matching)"
    out["verdict"] = verdict
    return out


# --- cadence test (H-cadence, 2026-11-28 pre-registration) ----------------

CADENCE_WINDOW = 60
CADENCE_POLICIES = ("lowvel", "v9", "v10")


def episode_cadence(row):
    """Touchdowns/s over the 60-step windows ending at each push, or None."""
    pushes = row["push_steps"]
    if not pushes:
        return None
    count = sum(
        any(p - CADENCE_WINDOW <= t < p for p in pushes) for t in row["touchdown_steps"]
    )
    return count * CONTROL_HZ / (CADENCE_WINDOW * len(pushes))


def cadence_episodes(rows):
    """Per-episode clusters of (cadence, pre_velocity, survived) push rows."""
    out = []
    for row in rows:
        cadence = episode_cadence(row)
        if cadence is None:
            continue
        out.append(
            [
                (cadence, e["pre_velocity"], float(e["survived"]))
                for e in push_events(row)
            ]
        )
    return out


def _corr(x, y):
    if len(x) < 3 or np.std(x) == 0 or np.std(y) == 0:
        return None
    return float(np.corrcoef(x, y)[0, 1])


def _residual(y, x):
    slope, intercept = np.polyfit(x, y, 1)
    return y - (slope * x + intercept)


def pooled_cadence_stats(by_seed):
    """Seed-centred pooled r, partial r (given pre-push velocity), tertiles."""
    cad, vel, surv = [], [], []
    for eps in by_seed:
        rows = np.array([r for ep in eps for r in ep])
        if len(rows) == 0:
            continue
        cad.append(rows[:, 0] - rows[:, 0].mean())
        vel.append(rows[:, 1] - rows[:, 1].mean())
        surv.append(rows[:, 2])
    cad, vel, surv = map(np.concatenate, (cad, vel, surv))
    r = _corr(cad, surv)
    partial = _corr(_residual(cad, vel), _residual(surv, vel))
    lo, hi = np.quantile(cad, [1 / 3, 2 / 3])
    return {
        "r": r,
        "partial_r_given_velocity": partial,
        "top_minus_bottom_third_survival": float(
            surv[cad >= hi].mean() - surv[cad <= lo].mean()
        ),
    }


def analyse_cadence(in_dir, boot=2000):
    by_policy = {p: [] for p in POLICIES}
    for seed in SEEDS:
        path = in_dir / f"gait_speed_seed_{seed}.json.gz"
        with gzip.open(path, "rt") as handle:
            policies = json.load(handle)["policies"]
        for p in POLICIES:
            by_policy[p].append(cadence_episodes(policies[p]["conditions"]["push_180"]))
    rng = np.random.default_rng(0)
    out = {"policies": {}}
    for p in POLICIES:
        per_seed = []
        for eps in by_policy[p]:
            rows = np.array([r for ep in eps for r in ep])
            ep_cad = np.array([ep[0][0] for ep in eps if ep])
            per_seed.append(
                {
                    "episodes": len(eps),
                    "pushes": len(rows),
                    "cadence_mean_hz": float(ep_cad.mean()),
                    "cadence_sd_hz": float(ep_cad.std(ddof=1)),
                    "r": _corr(rows[:, 0], rows[:, 2]),
                }
            )
        pooled = pooled_cadence_stats(by_policy[p])
        draws = []
        for _ in range(boot):
            sample = [
                [eps[i] for i in rng.integers(0, len(eps), len(eps))]
                for eps in by_policy[p]
            ]
            value = pooled_cadence_stats(sample)["r"]
            if value is not None:
                draws.append(value)
        pooled["r_ci95"] = [
            float(np.percentile(draws, 2.5)),
            float(np.percentile(draws, 97.5)),
        ]
        out["policies"][p] = {
            "per_seed": dict(zip(map(str, SEEDS), per_seed, strict=True)),
            "positive_seeds": sum(s["r"] is not None and s["r"] > 0 for s in per_seed),
            "pooled": pooled,
        }
    scored = {p: out["policies"][p] for p in CADENCE_POLICIES}
    if all(
        s["pooled"]["r_ci95"][0] > 0 and s["positive_seeds"] >= 4
        for s in scored.values()
    ):
        verdict = "holds"
    elif sum(s["pooled"]["r"] <= 0 for s in scored.values()) >= 2:
        verdict = "refuted"
    else:
        verdict = "inconclusive"
    out["verdict"] = verdict
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, choices=SEEDS)
    parser.add_argument("--episodes", type=int, default=100)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--analyse", type=Path, help="Directory of per-seed outputs.")
    parser.add_argument("--summary-out", type=Path)
    parser.add_argument(
        "--cadence",
        action="store_true",
        help="With --analyse, run the H-cadence test instead of H-slow.",
    )
    parser.add_argument(
        "--policies",
        default=",".join(POLICIES),
        help="Comma-separated policies to record (default: the H-slow four).",
    )
    parser.add_argument(
        "--episode-seed-base",
        type=int,
        help="First episode seed (default: the training seed).",
    )
    args = parser.parse_args()
    if args.cadence and not args.analyse:
        parser.error("--cadence requires --analyse")
    if args.analyse:
        result = (analyse_cadence if args.cadence else analyse)(args.analyse)
        text = json.dumps(result, indent=2) + "\n"
        if args.summary_out:
            args.summary_out.write_text(text)
        print(text)
        return
    if args.seed is None or args.out is None:
        parser.error("--seed and --out are required unless --analyse is given")
    if args.episodes < 1:
        parser.error("--episodes must be positive")
    policies = [key.strip() for key in args.policies.split(",") if key.strip()]
    unknown = sorted(set(policies) - set(CONFIGS))
    if unknown or not policies:
        parser.error(f"--policies must name some of {sorted(CONFIGS)}; got {unknown}")
    result = {
        "seed": args.seed,
        "episodes_per_condition": args.episodes,
        "episode_seed_base": (
            args.seed if args.episode_seed_base is None else args.episode_seed_base
        ),
        "terrains": {name: TERRAINS[name] for name in CONDITIONS},
        "policies": {
            key: evaluate(
                CONFIGS[key], args.seed, args.episodes, args.episode_seed_base
            )
            for key in policies
        },
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with gzip.GzipFile(args.out, "wb", mtime=0) as handle:
        handle.write(json.dumps(result).encode())


if __name__ == "__main__":
    main()
