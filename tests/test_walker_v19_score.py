"""The registered v19 obstacle scorer and the evaluator's pairing check."""

from __future__ import annotations

import copy
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import walker_v19_evaluation as evaluation  # noqa: E402
import walker_v19_score as scorer  # noqa: E402

from rl_framework.core.training.statistics import wilson_interval  # noqa: E402

N = scorer.EPISODES
CONDITIONS = (
    "flat",
    "uneven",
    "obstacles_2cm",
    "obstacles_3cm",
    "obstacles_10cm",
    "push_180",
    "push_strong",
    "push_timing",
)


def _arm(outcome):
    arm = {
        "fell": True,
        "end_step": 120,
        "approach_step": 70,
        "cross_step": None,
        "survived_60_after_crossing": None,
        "positive_force_contacts": [],
        "approach_matched": True,
    }
    if outcome == "success":
        arm.update(fell=False, end_step=800, cross_step=100)
        arm["survived_60_after_crossing"] = True
        arm["positive_force_contacts"] = [
            {"link": 2, "kind": "foot_top", "first_step": 80, "first_tick": 320}
        ]
    elif outcome == "post":
        arm.update(cross_step=100, end_step=130)
        arm["survived_60_after_crossing"] = False
    elif outcome == "entry":
        arm["positive_force_contacts"] = [
            {"link": 5, "kind": "foot_top", "first_step": 90, "first_tick": 362},
            {"link": 2, "kind": "toe_entry", "first_step": 80, "first_tick": 321},
        ]
    return arm


def _falls(base, count):
    return [
        {"episode_seed": base + i, "fell": i < count, "steps": 800} for i in range(N)
    ]


def _summary(count, displacement=10.0):
    return {
        "falls": count,
        "fall_ci95": list(wilson_interval(float(count), N)),
        "forward_displacement": displacement,
    }


def _policy(seed, key, box_successes, falls, displacement=10.0):
    base = scorer.episode_seed_base(seed)
    i = scorer.SEEDS.index(seed)
    digest = (
        scorer.REGISTERED_CHECKPOINTS["v18"][i] if key == "v18" else f"{seed:016x}"
    ) + "0" * 48
    box = [
        {
            "episode_seed": base + j,
            "flat": _arm("success"),
            "3cm": _arm("success" if j < box_successes else "entry"),
        }
        for j in range(N)
    ]
    return {
        "config": scorer.CONFIG_NAMES[key],
        "checkpoint_sha256": digest,
        "normalizer_sha256": "n" * 64,
        "transfer": {
            c: {
                "rows": _falls(base, falls[c]),
                "summary": _summary(falls[c], displacement),
            }
            for c in CONDITIONS
        },
        "forced_lift": {
            d: {"rows": _falls(0, falls["lift"]), "summary": _summary(falls["lift"])}
            for d in ("0.0", "0.4")
        },
        "reverse": {
            "rows": _falls(base, falls["reverse"]),
            "summary": {"falls": falls["reverse"]},
        },
        "box": {"limb_collision": False, "records": box},
    }


def _records(v18_box=60, v19_box=120, v19_course=60, v19_push=30, v19_disp=10.0):
    v18 = {c: 30 for c in CONDITIONS} | {
        "obstacles_3cm": 120,
        "lift": 20,
        "reverse": 50,
    }
    v19 = dict(v18) | {
        "obstacles_3cm": v19_course,
        "push_180": v19_push,
        "reverse": 70,
    }
    return {
        s: {
            "seed": s,
            "episode_seed_base": scorer.episode_seed_base(s),
            "episodes_per_condition": N,
            "parts": list(scorer.PARTS),
            "policies": {
                "v18": _policy(s, "v18", v18_box, v18),
                "v19": _policy(s, "v19", v19_box, v19, v19_disp),
            },
        }
        for s in scorer.SEEDS
    }


def test_box_outcome_classes_and_first_contact():
    assert scorer.box_outcome(_arm("success")) == "success"
    assert scorer.box_outcome(_arm("post")) == "post_cross_fall_within_60"
    assert scorer.box_outcome(_arm("entry")) == "pre_cross_fall_with_entry_contact"
    assert scorer.box_outcome(_arm("none")) == "pre_cross_fall_without_loaded_contact"
    censored = _arm("success") | {"survived_60_after_crossing": None}
    assert scorer.box_outcome(censored) == "censored_after_crossing"
    stall = _arm("none") | {"fell": False, "end_step": 800}
    assert scorer.box_outcome(stall) == "no_cross_no_fall"
    other = _arm("none")
    other["positive_force_contacts"] = [
        {"link": 2, "kind": "foot_top", "first_step": 80, "first_tick": 1}
    ]
    assert scorer.box_outcome(other) == "pre_cross_fall_with_other_contact"
    assert scorer.first_contact_kind(_arm("entry")) == "toe_entry"
    assert scorer.first_contact_kind(_arm("none")) == "none"


def test_clear_improvement_is_adopted(tmp_path):
    records = _records()
    assert scorer.check_provenance(records, tmp_path) == []
    scored = scorer.score(records)
    assert scored["primary"] == {"wins": 5, "verdict": "holds"}
    assert scored["repeated_course"]["passes"]
    assert all(r["passes"] for r in scored["retention"].values())
    assert scored["adopt_v19"]
    reverse = scored["reported"]["reverse_v19_minus_v18"]
    assert reverse["points"] == pytest.approx(10.0)
    assert scored["reported"]["box_success_v19_minus_v18"]["points"] == pytest.approx(
        30.0
    )
    pooled = scored["reported"]["box_pooled"]["v18"]
    assert pooled["outcomes"] == {
        "pre_cross_fall_with_entry_contact": 5 * (N - 60),
        "success": 5 * 60,
    }


def test_no_box_gain_is_refuted_and_course_failure_flags_inspection(tmp_path):
    scored = scorer.score(_records(v19_box=60))
    assert scored["primary"]["verdict"] == "refuted"
    assert not scored["adopt_v19"]
    scored = scorer.score(_records(v19_course=120))
    assert scored["primary"]["verdict"] == "holds"
    assert not scored["repeated_course"]["passes"]
    assert scored["inspect_repeated_exposure"]
    assert not scored["adopt_v19"]


def test_retention_failures_block_adoption():
    scored = scorer.score(_records(v19_push=60))
    assert not scored["retention"]["push_180"]["passes"]
    assert scored["retention"]["push_180"]["seeds_clearly_regressed"] == list(
        scorer.SEEDS
    )
    assert not scored["adopt_v19"]
    scored = scorer.score(_records(v19_disp=8.0))
    assert scored["retention"]["flat"] == {"seeds_ok": 0, "passes": False}
    assert not scored["adopt_v19"]


def test_provenance_rejects_wrong_block_checkpoint_and_pairing(tmp_path):
    records = _records()
    bad = copy.deepcopy(records)
    bad[21]["episode_seed_base"] = 4_021_000
    bad[22]["policies"]["v18"]["checkpoint_sha256"] = "f" * 64
    bad[23]["policies"]["v19"]["box"]["records"][5]["3cm"]["approach_matched"] = False
    bad[24]["policies"]["v19"]["checkpoint_sha256"] = bad[24]["policies"]["v18"][
        "checkpoint_sha256"
    ]
    bad[25]["parts"] = ["transfer", "box"]
    problems = scorer.check_provenance(bad, tmp_path)
    assert any("seed 21: episode base" in p for p in problems)
    assert any("seed 22 v18 checkpoint" in p for p in problems)
    assert any("seed 23 v19 box: 1 unmatched" in p for p in problems)
    assert any("seed 24: v19 checkpoint is v18's" in p for p in problems)
    assert any("seed 25: parts" in p for p in problems)

    local = tmp_path / scorer.CONFIG_NAMES["v19"] / "seed_21/checkpoints"
    local.mkdir(parents=True)
    (local / "final_model.zip").write_bytes(b"not the evaluated checkpoint")
    problems = scorer.check_provenance(records, tmp_path)
    assert problems == ["seed 21 v19: final_model.zip differs from record"]


def test_evaluator_pairing_check():
    flat = [b"a", b"b", b"c", b"d"]
    touched = {"first_manifold_step": 3}
    untouched = {"first_manifold_step": None}
    assert evaluation.approach_matched([b"a", b"b"], flat, touched)
    assert not evaluation.approach_matched([b"a", b"x"], flat, touched)
    assert not evaluation.approach_matched([], flat, touched)
    assert evaluation.approach_matched(flat, flat, untouched)
    assert not evaluation.approach_matched(flat[:3], flat, untouched)
    assert evaluation.registered_episode_base(23) == 6_023_000
    assert scorer.episode_seed_base(23) == 6_023_000
