"""Telemetry only: which reward terms explain v14's lower flat return vs v9?

The v14 result (2026-11-27) found flat return 3-14% below v9 in 5/5 seeds while
flat falls and displacement held. The walker reward is an exact sum of named
components, so the per-episode return splits exactly into per-term totals.
This script replays the registered evaluation's flat condition (same episode
seeds, same action-RNG seeding, same loop as scripts/walker_v14_evaluation.py)
for v9 and v14 and records every component's episode total plus the env's
episode summary (gait fractions, tilt, action magnitude).

Reading rule, fixed before the run:
- For each seed and component, delta = mean v14 episode total - mean v9 episode
  total, with a 95% bootstrap interval resampling each policy's episodes
  independently (2000 resamples). Episodes are not paired: trajectories diverge.
- A component is a **consistent contributor** to the drop if its interval lies
  entirely below 0 in >= 4/5 seeds, and **offsetting** if entirely above 0 in
  >= 4/5 seeds. Otherwise it is not consistent.
- Pooled share = sum over seeds of the component delta / sum of return deltas.
- Every step's component sum must equal its reward to 1e-5 (the VecEnv stores
  rewards as float32), and v9/v14
  return means are checked against the registered evaluation's flat summaries.
Observational: it says where the reward went, not why the policy changed.

Usage: python scripts/walker_flat_reward_decomposition.py --out F.json
Parallel: run each seed with --seeds S --out seed_S.json, then
  --combine seed_21.json,...,seed_25.json --out F.json
"""

import argparse
import gzip
import json
from pathlib import Path

import numpy as np
from stable_baselines3.common.utils import set_random_seed

from rl_framework.core.config.config import (
    DEFAULT_CONFIG_DIR,
    load_config,
    to_container,
)
from rl_framework.physics.locomotion.analysis import walker_diagnostics as wd

CONFIGS = {
    "v9": "walker_reward_v9_flight_cost",
    "v14": "walker_reward_v14_push_continuation",
}
EVAL_DIR = Path("docs/experiments/v14_push_2026-11-27")


def run_policy(config_name, seed, episodes):
    cfg = to_container(load_config(config_name, str(DEFAULT_CONFIG_DIR)))
    cfg["seed"] = cfg["environment"]["seed"] = seed
    cfg.setdefault("evaluation", {})["workers"] = 1
    cfg["environment"]["terrain"] = {"preset": "flat"}
    path = Path("outputs") / config_name / f"seed_{seed}/checkpoints/final_model.zip"
    model = wd._model_class(cfg).load(str(path), device="cpu")
    set_random_seed(seed, using_cuda=False)
    env = wd._evaluation_env(cfg, path, 1)
    rows = []
    try:
        env.env_method("set_episode_seed_base", seed)
        obs = env.reset()
        totals, ret, steps = {}, 0.0, 0
        while len(rows) < episodes:
            action, _ = model.predict(obs, deterministic=False)
            obs, rewards, done, infos = env.step(action)
            info = infos[0]
            ret += float(rewards[0])
            steps += 1
            components = info["reward_components"]
            if abs(sum(components.values()) - float(rewards[0])) > 1e-5:
                raise RuntimeError(f"components != reward at step {steps}")
            for name, value in components.items():
                totals[name] = totals.get(name, 0.0) + float(value)
            if not done[0]:
                continue
            summary = {
                k: float(v)
                for k, v in info["walker_episode"].items()
                if isinstance(v, (int, float)) and not k.startswith("reward_")
            }
            rows.append(
                {
                    "episode_seed": seed + len(rows),
                    "steps": steps,
                    "return": ret,
                    "fell": info["termination_reason"] != "time_limit",
                    "components": totals,
                    "summary": summary,
                }
            )
            totals, ret, steps = {}, 0.0, 0
    finally:
        env.close()
    return rows


def bootstrap_delta(a, b, rng, n=2000):
    a, b = np.asarray(a), np.asarray(b)
    draws = [
        b[rng.integers(0, len(b), len(b))].mean()
        - a[rng.integers(0, len(a), len(a))].mean()
        for _ in range(n)
    ]
    return float(b.mean() - a.mean()), [
        float(np.percentile(draws, 2.5)),
        float(np.percentile(draws, 97.5)),
    ]


def registered_flat_return(seed, policy):
    path = EVAL_DIR / f"seed_{seed}.json.gz"
    if not path.exists():
        return None
    with gzip.open(path, "rt") as handle:
        data = json.load(handle)
    return data["policies"][policy]["transfer"]["flat"]["summary"]["return"]


def analyse(seed, runs):
    rng = np.random.default_rng(seed)
    v9, v14 = runs["v9"], runs["v14"]
    names = sorted(v9[0]["components"])
    out = {"components": {}, "summary": {}, "check": {}}
    for key in ("return", "steps"):
        delta, ci = bootstrap_delta([r[key] for r in v9], [r[key] for r in v14], rng)
        out[key] = {
            "v9": float(np.mean([r[key] for r in v9])),
            "v14": float(np.mean([r[key] for r in v14])),
            "delta": delta,
            "ci95": ci,
        }
    for name in names:
        a = [r["components"][name] for r in v9]
        b = [r["components"][name] for r in v14]
        delta, ci = bootstrap_delta(a, b, rng)
        out["components"][name] = {
            "v9": float(np.mean(a)),
            "v14": float(np.mean(b)),
            "delta": delta,
            "ci95": ci,
        }
    for key in sorted(v9[0]["summary"]):
        a = [r["summary"][key] for r in v9]
        b = [r["summary"][key] for r in v14]
        delta, ci = bootstrap_delta(a, b, rng)
        out["summary"][key] = {
            "v9": float(np.mean(a)),
            "v14": float(np.mean(b)),
            "delta": delta,
            "ci95": ci,
        }
    for policy, rows in runs.items():
        expected = registered_flat_return(seed, policy)
        got = float(np.mean([r["return"] for r in rows]))
        out["check"][policy] = {
            "falls": sum(r["fell"] for r in rows),
            "return": got,
            "registered_return": expected,
            "matches": expected is not None and abs(got - expected) < 1e-6,
        }
    return out


def pooled(per_seed):
    names = sorted(next(iter(per_seed.values()))["components"])
    total = sum(s["return"]["delta"] for s in per_seed.values())
    result = {"return_delta_sum": total, "components": {}}
    for name in names:
        cells = [s["components"][name] for s in per_seed.values()]
        delta = sum(c["delta"] for c in cells)
        below = sum(c["ci95"][1] < 0 for c in cells)
        above = sum(c["ci95"][0] > 0 for c in cells)
        if below >= 4:
            reading = "consistent contributor"
        elif above >= 4:
            reading = "offsetting"
        else:
            reading = "not consistent"
        result["components"][name] = {
            "delta_sum": delta,
            "share_of_drop": delta / total if total else float("nan"),
            "seeds_below_zero": below,
            "seeds_above_zero": above,
            "reading": reading,
        }
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", default="21,22,23,24,25")
    parser.add_argument("--episodes", type=int, default=100)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--combine", help="comma-separated per-seed outputs")
    args = parser.parse_args()
    raw, per_seed = {}, {}
    if args.combine:
        for part in args.combine.split(","):
            per_seed.update(json.loads(Path(part).read_text())["per_seed"])
    for seed in [] if args.combine else [int(s) for s in args.seeds.split(",")]:
        runs = {k: run_policy(cfg, seed, args.episodes) for k, cfg in CONFIGS.items()}
        raw[str(seed)] = runs
        per_seed[str(seed)] = analyse(seed, runs)
        print(seed, "done", json.dumps(per_seed[str(seed)]["check"]), flush=True)
    result = {
        "episodes": args.episodes,
        "per_seed": per_seed,
        "pooled": pooled(per_seed),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    if raw:
        with gzip.open(args.out.with_suffix(".raw.json.gz"), "wt") as handle:
            json.dump(raw, handle)
    for name, row in sorted(
        result["pooled"]["components"].items(), key=lambda kv: kv[1]["delta_sum"]
    ):
        print(
            f"{name:26s} delta_sum {row['delta_sum']:9.1f} "
            f"share {row['share_of_drop']:6.2f} below {row['seeds_below_zero']} "
            f"above {row['seeds_above_zero']} {row['reading']}"
        )


if __name__ == "__main__":
    main()
