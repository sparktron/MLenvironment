"""Training-time swing-leg perturbation: config, bookkeeping, probe equivalence."""

from __future__ import annotations

import numpy as np
import pytest

from rl_framework.core.registry import evaluation_env_config
from rl_framework.physics.locomotion.config import SwingPerturbationConfig
from rl_framework.physics.locomotion.perturbations import (
    SWING_LEG_JOINTS,
    SWING_LIFT_DIRECTION,
    SwingPerturber,
)
from rl_framework.physics.locomotion.validation import validate_config
from rl_framework.physics.locomotion.walker_bullet import WalkerBulletEnv

ALWAYS = {"probability": 1.0, "dose_range": [0.4, 0.4], "pulse_steps": 8}


def test_config_defaults_off_and_rejects_bad_values():
    cfg = SwingPerturbationConfig.from_dict({})
    assert not cfg.enabled and cfg.pulse_steps == 8
    assert SwingPerturbationConfig.from_dict(ALWAYS).enabled
    for bad, match in (
        ({"probabilty": 0.5}, "Unknown"),
        ({"probability": 1.5}, r"\[0, 1\]"),
        ({"dose_range": [0.5, 0.2]}, "low <= high"),
        ({"dose_range": [0.1]}, "low <= high"),
        ({"pulse_steps": 0}, "at least 1"),
    ):
        with pytest.raises(ValueError, match=match):
            SwingPerturbationConfig.from_dict(bad)


def test_validate_config_checks_the_section():
    validate_config({"environment": {"swing_perturbation": ALWAYS}})
    with pytest.raises(ValueError, match="mapping"):
        validate_config({"environment": {"swing_perturbation": 0.3}})
    with pytest.raises(ValueError, match="Unknown"):
        validate_config({"environment": {"swing_perturbation": {"dose": 0.4}}})


def test_evaluation_env_drops_the_training_perturbation():
    env_cfg = {"type": "walker_bullet", "swing_perturbation": ALWAYS, "seed": 3}
    scored = evaluation_env_config(env_cfg, {})
    assert "swing_perturbation" not in scored and scored["seed"] == 3
    assert "swing_perturbation" in env_cfg


def _probe_reference(contacts, pulse_steps, dose):
    """The probe's loop in scripts/walker_forced_lift.py, on a contact trace."""
    contact, since = [True, True], [pulse_steps, pulse_steps]
    offsets = []
    for now in contacts:
        step = np.zeros(10, dtype=np.float32)
        for leg, (hip, knee) in enumerate(SWING_LEG_JOINTS):
            if not contact[leg] and since[leg] < pulse_steps:
                step[hip] += dose * SWING_LIFT_DIRECTION[0]
                step[knee] += dose * SWING_LIFT_DIRECTION[1]
        offsets.append(step)
        for leg in (0, 1):
            if contact[leg] and not now[leg]:
                since[leg] = 0
            elif not now[leg]:
                since[leg] += 1
        contact = list(now)
    return offsets


def test_perturber_matches_the_probe_bookkeeping():
    rng = np.random.default_rng(1)
    contacts = [tuple(bool(c) for c in rng.random(2) < 0.6) for _ in range(400)]
    perturber = SwingPerturber(SwingPerturbationConfig.from_dict(ALWAYS), seed=0)
    zero = np.zeros(10, dtype=np.float32)
    got = []
    for now in contacts:
        action, _ = perturber.apply(zero)
        got.append(action)
        perturber.observe(now)
    want = _probe_reference(contacts, 8, 0.4)
    np.testing.assert_allclose(np.array(got), np.array(want), atol=1e-6)
    assert perturber.pulses_started > 10


def test_perturber_probability_and_clipping():
    cfg = SwingPerturbationConfig.from_dict(
        {"probability": 0.0, "dose_range": [0.4, 0.4]}
    )
    action = np.full(10, 0.9, dtype=np.float32)
    off = SwingPerturber(cfg, seed=0)
    off.observe((False, False))
    out, active = off.apply(action)
    assert out is action and not active

    on = SwingPerturber(SwingPerturbationConfig.from_dict(ALWAYS), seed=0)
    on.observe((False, True))  # right foot lifts off
    out, active = on.apply(action)
    assert active
    assert out[1] == pytest.approx(1.0)  # 0.9 + 0.4 knee, clipped
    assert out[0] == pytest.approx(0.9 - 0.24)
    assert out[4] == pytest.approx(0.9)  # left leg untouched
    assert action[1] == pytest.approx(0.9)  # input not mutated


def test_dose_draws_are_reproducible_and_within_range():
    cfg = SwingPerturbationConfig.from_dict(
        {"probability": 0.5, "dose_range": [0.2, 0.6]}
    )
    trace = [(i % 3 != 0, i % 4 != 0) for i in range(300)]

    def doses(seed):
        p = SwingPerturber(cfg, seed=seed)
        out = []
        for now in trace:
            p.observe(now)
            out.append(tuple(p._dose))
        return out, p.pulses_started

    a, n = doses(5)
    assert (a, n) == doses(5)
    assert a != doses(6)[0]
    drawn = [d for pair in a for d in pair if d > 0]
    assert drawn and all(0.2 <= d <= 0.6 for d in drawn)
    lift_offs = sum(
        1
        for i in range(1, 300)
        for leg in (0, 1)
        if trace[i - 1][leg] and not trace[i][leg]
    )
    assert 0.3 * lift_offs < n < 0.7 * lift_offs


def _rollout(env_cfg, steps=150, probe_dose=None):
    """Run fixed pseudo-random actions; optionally add the probe by hand."""
    env = WalkerBulletEnv(env_cfg)
    rng = np.random.default_rng(7)
    contact, since = [True, True], [8, 8]
    xs, pulses = [], 0
    try:
        env.reset(seed=11)
        for _ in range(steps):
            a = np.clip(rng.normal(0, 0.6, 10), -1, 1).astype(np.float32)
            if probe_dose is not None:
                for leg, (hip, knee) in enumerate(SWING_LEG_JOINTS):
                    if not contact[leg] and since[leg] < 8:
                        a[hip] += probe_dose * SWING_LIFT_DIRECTION[0]
                        a[knee] += probe_dose * SWING_LIFT_DIRECTION[1]
                a = np.clip(a, -1, 1)
            _, _, terminated, truncated, info = env.step(a)
            now = (bool(info["right_foot_contact"]), bool(info["left_foot_contact"]))
            for leg in (0, 1):
                if contact[leg] and not now[leg]:
                    since[leg] = 0
                elif not now[leg]:
                    since[leg] += 1
            contact = list(now)
            pulses += bool(info["swing_pulse"])
            xs.append((info["x_position"], info["z_position"]))
            if terminated or truncated:
                break
    finally:
        env.close()
    return np.array(xs), pulses


def test_env_perturbation_equals_the_evaluator_probe():
    base = {"seed": 0, "observation": {"version": "v2", "coordinate_free": True}}
    trained, pulses = _rollout({**base, "swing_perturbation": ALWAYS})
    probed, none = _rollout(base, probe_dose=0.4)
    assert pulses > 0 and none == 0
    np.testing.assert_array_equal(trained, probed)


def test_disabled_section_leaves_rollouts_unchanged():
    base = {"seed": 0, "observation": {"version": "v2", "coordinate_free": True}}
    plain, _ = _rollout(base)
    off, pulses = _rollout(
        {**base, "swing_perturbation": {"probability": 0.0, "dose_range": [0.4, 0.4]}}
    )
    assert pulses == 0
    np.testing.assert_array_equal(plain, off)
