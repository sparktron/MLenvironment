"""Held-out swing-perturbation probe and its registered scorer."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import walker_swing_probe as probe  # noqa: E402
import walker_swing_probe_score as scorer  # noqa: E402

from rl_framework.physics.locomotion.config import (  # noqa: E402
    SwingPerturbationConfig,
)
from rl_framework.physics.locomotion.perturbations import SwingPerturber  # noqa: E402


def _trace(n=400, seed=1):
    rng = np.random.default_rng(seed)
    return [tuple(bool(c) for c in rng.random(2) < 0.6) for _ in range(n)]


def _offsets(name, trace):
    spec = probe.probe_spec(name)
    contact = [True, True]
    since = [spec["delay"] + spec["pulse_steps"]] * 2
    out = []
    for now in trace:
        out.append(probe.probe_offsets(contact, since, spec))
        probe.advance_liftoff(contact, since, now)
    return np.array(out)


def test_trained_probe_matches_the_training_perturbation():
    trace = _trace()
    cfg = SwingPerturbationConfig.from_dict(
        {"probability": 1.0, "dose_range": [0.4, 0.4], "pulse_steps": 8}
    )
    perturber = SwingPerturber(cfg, seed=0)
    zero = np.zeros(10, dtype=np.float32)
    want = []
    for now in trace:
        action, _ = perturber.apply(zero)
        want.append(action)
        perturber.observe(now)
    np.testing.assert_array_equal(_offsets("trained", trace), np.array(want))
    assert not _offsets("none", trace).any()


def test_variants_differ_from_trained_as_specified():
    trace = _trace()
    trained = _offsets("trained", trace)
    np.testing.assert_allclose(_offsets("dose_0.7", trace), 1.75 * trained, atol=1e-6)
    np.testing.assert_allclose(_offsets("reverse", trace), -0.5 * trained, atol=1e-6)
    hip = _offsets("hip_only", trace)
    assert not hip[:, [1, 4]].any() and hip[:, [0, 3]].min() == pytest.approx(-0.4)
    assert not _offsets("late", trace)[:5].any()


def test_late_pulse_starts_after_the_delay():
    spec = probe.probe_spec("late")
    contact, since = [True, True], [12, 12]
    active = []
    for now in [(False, True)] * 14:
        active.append(bool(probe.probe_offsets(contact, since, spec)[1]))
        probe.advance_liftoff(contact, since, now)
    # Step 0 sees the pre-lift contact; airborne steps since=0.. follow.
    assert active == [False] * 5 + [True] * 8 + [False]


def test_stance_pulse_hits_the_grounded_leg_only():
    spec = probe.probe_spec("stance")
    off = probe.probe_offsets([False, True], [0, 8], spec)  # right swings
    assert off[3] == pytest.approx(-0.24) and off[4] == pytest.approx(0.4)
    assert not off[[0, 1]].any()
    flight = probe.probe_offsets([False, False], [0, 0], spec)
    assert not flight.any()


def _records(v18_rate=0.1, v17_rate=0.4, v14_rate=0.4, trained=None, n=200):
    rng = np.random.default_rng(3)
    records = {}
    specs = {k: probe.probe_spec(k) for k in probe.PROBES}
    for i, seed in enumerate(scorer.SEEDS):
        base = scorer.episode_seed_base(seed)
        policies = {}
        draws = {name: rng.random(n) for name in probe.PROBES}  # paired episodes
        for policy, rate in (("v14", v14_rate), ("v17", v17_rate), ("v18", v18_rate)):
            probes = {}
            for name in probe.PROBES:
                r = trained[policy] if (trained and name == "trained") else rate
                rows = [
                    {"episode_seed": base + k, "fell": bool(draws[name][k] < r)}
                    for k in range(n)
                ]
                falls = sum(x["fell"] for x in rows)
                probes[name] = {
                    "rows": rows,
                    "summary": {
                        "falls": falls,
                        "fall_ci95": list(scorer_wilson(falls, n)),
                    },
                }
            policies[policy] = {
                "checkpoint_sha256": scorer.REGISTERED_CHECKPOINTS[policy][i]
                + "0" * 48,
                "probes": probes,
            }
        records[seed] = {
            "episode_seed_base": base,
            "episodes_per_condition": n,
            "probes": json.loads(json.dumps(specs)),
            "policies": policies,
        }
    return records


def scorer_wilson(falls, n):
    from rl_framework.physics.locomotion.analysis.walker_diagnostics import (
        wilson_interval,
    )

    return wilson_interval(float(falls), n)


def test_scorer_holds_refutes_and_voids():
    good = _records()
    assert scorer.check_provenance(good) == []
    out = scorer.score(good)
    assert out["validity"]["valid"] and out["primary"]["verdict"] == "holds"
    assert set(out["per_probe"]["generalises"]) == set(probe.HELD_OUT)
    assert out["weakness_flags"] == []

    same = scorer.score(
        _records(v18_rate=0.4, trained={"v14": 0.4, "v17": 0.4, "v18": 0.1})
    )
    assert same["primary"]["verdict"] == "refuted"

    void = scorer.score(_records(trained={"v14": 0.4, "v17": 0.4, "v18": 0.4}))
    assert void["primary"]["verdict"] == "void"

    weak = scorer.score(_records(v18_rate=0.3, v17_rate=0.4, v14_rate=0.1))
    assert set(weak["weakness_flags"]) == set(probe.HELD_OUT)


def test_provenance_rejects_wrong_blocks_and_checkpoints():
    records = _records()
    records[21]["episode_seed_base"] = 21
    records[22]["policies"]["v18"]["checkpoint_sha256"] = "f" * 64
    records[23]["probes"]["late"]["delay"] = 3
    problems = scorer.check_provenance(records)
    assert any("seed 21: episode base" in p for p in problems)
    assert any("seed 22 v18 checkpoint" in p for p in problems)
    assert any("seed 23: probe definitions" in p for p in problems)
