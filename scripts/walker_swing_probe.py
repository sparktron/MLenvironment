"""Held-out swing-perturbation probe for the 2026-12-05 pre-registration.

v18 was trained with forced-lift pulses (dose 0.2-0.6, 8 steps from raw
lift-off, direction hip -0.6 / knee +1.0 on the lifting leg) and its
forced-lift test (dose 0.4) was therefore in-distribution. This probe applies
perturbations of the same kind that v18 never saw in training:

- ``dose_0.7``: a dose just above the trained range (0.2-0.6).
- ``late``: the trained pulse, starting 4 steps after lift-off (mid-swing).
- ``reverse``: dose 0.2 in the opposite direction (hip +0.6, knee -1.0),
  driving the swing foot down rather than up.
- ``stance``: the trained pulse applied to the *other* leg while it is in
  contact, for the first 8 steps of each swing.
- ``hip_only``: hip -1.0, knee 0 on the swing leg.

``none`` (no pulse) and ``trained`` (the in-distribution dose 0.4 pulse, step
for step the env's ``SwingPerturber`` and ``walker_forced_lift.run_dose``) are
the paired baseline and the validity check. Doses were calibrated on v14 and
v17 only (12 episodes x 3 seeds, episode block 910000+): v17 falls in nearly
every episode at any dose of 0.5 or more, and at reverse dose 0.4 v18 fell in
every smoke episode, hence reverse 0.2. Every probe replays the same
episode seeds with the same action-sampling seed, so comparisons are paired
across probes and policies. The policy samples stochastically, as in every
registered evaluation.

Usage: PYTHONPATH=scripts python scripts/walker_swing_probe.py --seed 21 \
    --episode-seed-base 5021000 --out F.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from stable_baselines3.common.utils import set_random_seed
from walker_v14_evaluation import CONFIGS

from rl_framework.core.config.config import (
    DEFAULT_CONFIG_DIR,
    load_config,
    to_container,
)
from rl_framework.physics.locomotion.analysis import walker_diagnostics as wd
from rl_framework.physics.locomotion.perturbations import (
    SWING_LEG_JOINTS,
    SWING_LIFT_DIRECTION,
)

FALL_REASONS = {"torso_contact", "min_height", "max_height", "physics_divergence"}
PULSE_STEPS = 8
PROBES: dict[str, dict] = {
    "none": {"dose": 0.0},
    "trained": {"dose": 0.4},
    "dose_0.7": {"dose": 0.7},
    "late": {"dose": 0.4, "delay": 4},
    "reverse": {"dose": 0.2, "direction": (0.6, -1.0)},
    "stance": {"dose": 0.4, "target": "stance"},
    "hip_only": {"dose": 0.4, "direction": (-1.0, 0.0)},
}
HELD_OUT = ("dose_0.7", "late", "reverse", "stance", "hip_only")
DEFAULT_POLICIES = ("v14", "v17", "v18")


def probe_spec(name: str) -> dict:
    spec = {
        "dose": 0.0,
        "pulse_steps": PULSE_STEPS,
        "delay": 0,
        "direction": SWING_LIFT_DIRECTION,
        "target": "swing",
    }
    spec.update(PROBES[name])
    return spec


def probe_offsets(contact, since_liftoff, spec) -> np.ndarray:
    """The 10-D action offset for this step, from the previous step's contacts.

    A leg is *pulsing* while it is airborne and ``delay <= since < delay +
    pulse_steps`` steps after its raw lift-off. ``swing`` adds the offset to
    the pulsing leg; ``stance`` adds it to the other leg if that leg is down.
    """
    out = np.zeros(10, dtype=np.float32)
    if spec["dose"] == 0.0:
        return out
    start, end = spec["delay"], spec["delay"] + spec["pulse_steps"]
    for leg in (0, 1):
        if contact[leg] or not start <= since_liftoff[leg] < end:
            continue
        target = leg if spec["target"] == "swing" else 1 - leg
        if spec["target"] == "stance" and not contact[target]:
            continue
        hip, knee = SWING_LEG_JOINTS[target]
        out[hip] += spec["dose"] * spec["direction"][0]
        out[knee] += spec["dose"] * spec["direction"][1]
    return out


def advance_liftoff(contact, since_liftoff, now):
    """Update lift-off bookkeeping in place (the env's and probe's rule)."""
    for leg in (0, 1):
        if contact[leg] and not now[leg]:
            since_liftoff[leg] = 0
        elif not now[leg]:
            since_liftoff[leg] += 1
        contact[leg] = bool(now[leg])


def run_probe(model, env, first, episodes, spec):
    """Episodes ``first..first+episodes-1``, as in ``walker_forced_lift``."""
    rows = []
    for ep in range(episodes):
        env.seed(first + ep)
        obs = env.reset()
        done, ret, steps, pulses, reason = False, 0.0, 0, 0, None
        contact = [True, True]
        since = [spec["delay"] + spec["pulse_steps"]] * 2
        while not done:
            a, _ = model.predict(obs, deterministic=False)
            a = np.array(a, dtype=np.float32)
            offset = probe_offsets(contact, since, spec)
            if offset.any():
                pulses += 1
                a = np.clip(a + offset[None, :], -1.0, 1.0)
            else:
                a = np.clip(a, -1.0, 1.0)
            obs, r, d, infos = env.step(a)
            info = infos[0]
            advance_liftoff(
                contact,
                since,
                (bool(info["right_foot_contact"]), bool(info["left_foot_contact"])),
            )
            reason = info.get("termination_reason")
            ret += float(r[0])
            steps += 1
            done = bool(d[0])
        rows.append(
            {
                "episode_seed": first + ep,
                "steps": steps,
                "return": ret,
                "fell": reason in FALL_REASONS,
                "pulse_steps": pulses,
                "termination_reason": reason,
            }
        )
    return rows


def warm_up(model, env, first):
    """Run and discard one episode on seed ``first - 1``.

    The first episode a freshly built evaluation env runs differs from a
    replay of the same seed later (``walker_forced_lift.run_dose`` shows the
    same). Without this, the first probe's first episode would not be paired
    with the other probes' first episodes.
    """
    set_random_seed(first - 1, using_cuda=False)
    run_probe(model, env, first - 1, 1, probe_spec("none"))


def probe_summary(rows):
    falls = sum(r["fell"] for r in rows)
    return {
        "falls": falls,
        "episodes": len(rows),
        "fall_ci95": list(wd.wilson_interval(float(falls), len(rows))),
        "return_mean": float(np.mean([r["return"] for r in rows])),
        "steps_mean": float(np.mean([r["steps"] for r in rows])),
        "pulse_steps_mean": float(np.mean([r["pulse_steps"] for r in rows])),
    }


def evaluate(config_name, seed, episodes, first):
    cfg = to_container(load_config(config_name, str(DEFAULT_CONFIG_DIR)))
    cfg["seed"] = cfg["environment"]["seed"] = seed
    cfg["environment"]["terrain"] = {"preset": "flat"}
    path = Path("outputs") / config_name / f"seed_{seed}/checkpoints/final_model.zip"
    model = wd._model_class(cfg).load(str(path), device="cpu")
    result = {
        "config": config_name,
        "checkpoint_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "normalizer_sha256": hashlib.sha256(
            path.with_name("final_model_vecnormalize.pkl").read_bytes()
        ).hexdigest(),
        "probes": {},
    }
    env = wd._evaluation_env(cfg, path, 1)
    try:
        warm_up(model, env, first)
        for name in PROBES:
            set_random_seed(first, using_cuda=False)
            rows = run_probe(model, env, first, episodes, probe_spec(name))
            result["probes"][name] = {"rows": rows, "summary": probe_summary(rows)}
            print(
                config_name,
                seed,
                name,
                json.dumps(result["probes"][name]["summary"]),
                flush=True,
            )
    finally:
        env.close()
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", required=True, type=int, choices=range(21, 26))
    parser.add_argument("--episodes", type=int, default=200)
    parser.add_argument("--episode-seed-base", type=int, required=True)
    parser.add_argument("--policies", default=",".join(DEFAULT_POLICIES))
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    if args.episodes < 1:
        parser.error("--episodes must be positive")
    policies = [key.strip() for key in args.policies.split(",") if key.strip()]
    unknown = sorted(set(policies) - set(CONFIGS))
    if unknown or not policies:
        parser.error(f"--policies must name some of {sorted(CONFIGS)}; got {unknown}")
    result = {
        "seed": args.seed,
        "episodes_per_condition": args.episodes,
        "episode_seed_base": args.episode_seed_base,
        "probes": {name: probe_spec(name) for name in PROBES},
        "policies": {
            key: evaluate(
                CONFIGS[key], args.seed, args.episodes, args.episode_seed_base
            )
            for key in policies
        },
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
