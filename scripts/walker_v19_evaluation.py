"""Record the registered v19 obstacle test for one seed (frozen v18 vs v19).

The rules are the 2026-12-05 v19 pre-registration in
docs/walker_learning_history.md. For each policy this records, on the paired
episode seeds ``6_000_000 + 1000 * seed + index``:

- ``transfer`` and ``forced_lift``: ``walker_v14_evaluation.evaluate``
  unchanged. It covers flat, uneven 2.5 cm, the randomized-spacing 2/3/10 cm
  obstacle courses, push_180, push_strong, push_timing, and the forced-lift
  doses 0.0 and 0.4 (eight steps).
- ``box``: the registered v14 first-obstacle replay
  (``walker_obstacle_diagnostic.replay``) on one 3 cm box from x = 1.10 to
  1.30 m, plus its flat arm, which marks the same location without a
  collider. Each arm builds a fresh world and seeds the policy with the
  episode seed. The flat arm checks that the 3 cm arm matches it bitwise
  before the first contact manifold, as registered for v14. A mismatch is
  recorded as ``approach_matched: false`` rather than stopping the run; the
  scorer refuses to score if any record is unmatched.
- ``reverse``: the held-out swing probe's ``reverse`` pulse (dose 0.2, hip
  +0.6 / knee -1.0, eight steps from lift-off) on flat ground, after the
  probe's warm-up episode on seed ``first - 1``.

Every evaluation env goes through ``walker_diagnostics._evaluation_env``,
which loads the checkpoint's frozen normalizer and drops the training-time
swing perturbation. Actions are sampled stochastically.

Usage (one CPU process per seed):
    OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH=scripts \
        python scripts/walker_v19_evaluation.py --seed 21 \
        --out docs/experiments/v19_obstacle_continuation_2026-12-05/v19_seed_21.json.gz
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
from pathlib import Path

from stable_baselines3.common.utils import set_random_seed
from walker_obstacle_diagnostic import replay
from walker_swing_probe import probe_spec, probe_summary, run_probe, warm_up
from walker_v14_evaluation import CONFIGS, TERRAINS
from walker_v14_evaluation import evaluate as transfer_and_lift

from rl_framework.core.config.config import (
    DEFAULT_CONFIG_DIR,
    load_config,
    to_container,
)
from rl_framework.physics.locomotion.analysis import walker_diagnostics as wd

POLICIES = ("v18", "v19")
EPISODES = 200
BOX_HEIGHTS = {"flat": 0.0, "3cm": 0.03}
REVERSE_PROBE = "reverse"
PARTS = ("transfer", "box", "reverse")


def registered_episode_base(seed: int) -> int:
    return 6_000_000 + 1000 * seed


def _setup(config_name, seed):
    cfg = to_container(load_config(config_name, str(DEFAULT_CONFIG_DIR)))
    cfg["seed"] = cfg["environment"]["seed"] = seed
    cfg.setdefault("evaluation", {})["workers"] = 1
    path = Path("outputs") / config_name / f"seed_{seed}/checkpoints/final_model.zip"
    model = wd._model_class(cfg).load(str(path), device="cpu")
    return cfg, path, model


def approach_matched(box_hashes, flat_hashes, box_outcome) -> bool:
    """The v14 diagnostic's pairing check, as a flag instead of an error.

    The 3 cm arm must reproduce flat bitwise (action, observation, torso x,
    z and forward velocity) for every control step before its first contact
    manifold; a replay that never touches the box must match for the whole
    episode.
    """
    common = min(len(box_hashes), len(flat_hashes))
    if not common or common != len(box_hashes):
        return False
    if box_hashes[:common] != flat_hashes[:common]:
        return False
    if box_outcome["first_manifold_step"] is None and box_hashes != flat_hashes:
        return False
    return True


def box_records(config_name, seed, episodes, first):
    cfg, path, model = _setup(config_name, seed)
    records, limb_collision = [], None
    for index in range(episodes):
        episode_seed = first + index
        outcomes, hashes = {}, {}
        for name, height in BOX_HEIGHTS.items():
            outcomes[name], hashes[name], limb_collision = replay(
                cfg, path, model, episode_seed, height
            )
        outcomes["3cm"]["approach_matched"] = approach_matched(
            hashes["3cm"], hashes["flat"], outcomes["3cm"]
        )
        # The flat arm only checks pairing; its contact trace is empty.
        outcomes["flat"].pop("trace")
        records.append({"episode_seed": episode_seed, **outcomes})
        if (index + 1) % 20 == 0:
            print(f"{config_name} {seed} box {index + 1}/{episodes}", flush=True)
    return {"limb_collision": limb_collision, "records": records}


def reverse_rows(config_name, seed, episodes, first):
    cfg, path, model = _setup(config_name, seed)
    cfg["environment"]["terrain"] = TERRAINS["flat"]
    env = wd._evaluation_env(cfg, path, 1)
    try:
        warm_up(model, env, first)
        set_random_seed(first, using_cuda=False)
        rows = run_probe(model, env, first, episodes, probe_spec(REVERSE_PROBE))
    finally:
        env.close()
    return {"rows": rows, "summary": probe_summary(rows)}


def _digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def evaluate(key, seed, episodes, first, parts=PARTS):
    config_name = CONFIGS[key]
    path = Path("outputs") / config_name / f"seed_{seed}/checkpoints/final_model.zip"
    result = {
        "config": config_name,
        "checkpoint_sha256": _digest(path),
        "normalizer_sha256": _digest(path.with_name("final_model_vecnormalize.pkl")),
    }
    if "transfer" in parts:
        recorded = transfer_and_lift(config_name, seed, episodes, first)
        for field in ("checkpoint_sha256", "normalizer_sha256"):
            if recorded[field] != result[field]:
                raise RuntimeError(f"{key} seed {seed}: {field} changed mid-run")
        result["transfer"] = recorded["transfer"]
        result["forced_lift"] = recorded["forced_lift"]
    if "box" in parts:
        result["box"] = box_records(config_name, seed, episodes, first)
        print(config_name, seed, "box done", flush=True)
    if "reverse" in parts:
        result["reverse"] = reverse_rows(config_name, seed, episodes, first)
        print(
            config_name,
            seed,
            "reverse",
            json.dumps(result["reverse"]["summary"]),
            flush=True,
        )
    for field, name in (
        ("checkpoint_sha256", "final_model.zip"),
        ("normalizer_sha256", "final_model_vecnormalize.pkl"),
    ):
        if _digest(path.with_name(name)) != result[field]:
            raise RuntimeError(f"{key} seed {seed}: {name} changed mid-run")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", required=True, type=int, choices=range(21, 26))
    parser.add_argument("--episodes", type=int, default=EPISODES)
    parser.add_argument(
        "--episode-seed-base",
        type=int,
        help="First episode seed (default: the registered 6000000 + 1000 * seed).",
    )
    parser.add_argument("--policies", default=",".join(POLICIES))
    parser.add_argument(
        "--parts",
        default=",".join(PARTS),
        help="Comma-separated subset of transfer,box,reverse (smoke tests only).",
    )
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    if args.episodes < 1:
        parser.error("--episodes must be positive")
    policies = [k.strip() for k in args.policies.split(",") if k.strip()]
    unknown = sorted(set(policies) - set(CONFIGS))
    if unknown or not policies:
        parser.error(f"--policies must name some of {sorted(CONFIGS)}; got {unknown}")
    parts = tuple(k.strip() for k in args.parts.split(",") if k.strip())
    if not parts or set(parts) - set(PARTS):
        parser.error(f"--parts must name some of {PARTS}")
    first = (
        registered_episode_base(args.seed)
        if args.episode_seed_base is None
        else args.episode_seed_base
    )
    result = {
        "seed": args.seed,
        "episodes_per_condition": args.episodes,
        "episode_seed_base": first,
        "parts": list(parts),
        "box_heights": BOX_HEIGHTS,
        "reverse_probe": probe_spec(REVERSE_PROBE),
        "policies": {
            key: evaluate(key, args.seed, args.episodes, first, parts)
            for key in policies
        },
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_bytes(gzip.compress(json.dumps(result).encode(), mtime=0))


if __name__ == "__main__":
    main()
