"""The registered v20 scorer and the evaluator's proximity pairing check."""

from __future__ import annotations

import copy
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import walker_v20_evaluation as evaluation  # noqa: E402
import walker_v20_score as scorer  # noqa: E402
from test_walker_v19_score import CONDITIONS, N, _arm, _falls, _summary  # noqa: E402


def _policy(seed, key, box_successes, falls, displacement=10.0):
    base = scorer.episode_seed_base(seed)
    i = scorer.SEEDS.index(seed)
    registered = scorer.REGISTERED_CHECKPOINTS.get(key)
    digest = (registered[i] if registered else f"{seed:016x}") + "0" * 48
    box = []
    for j in range(N):
        arm = _arm("success" if j < box_successes else "entry")
        arm["first_proximity_step"] = 70
        box.append({"episode_seed": base + j, "flat": _arm("success"), "3cm": arm})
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


def _records(v20_box=120, v20_push=30, v19_push=60, v20_lift=20):
    v18 = {c: 30 for c in CONDITIONS} | {
        "obstacles_3cm": 120,
        "lift": 20,
        "reverse": 50,
    }
    v20 = dict(v18) | {
        "obstacles_3cm": 60,
        "push_180": v20_push,
        "lift": v20_lift,
    }
    v19 = dict(v18) | {"obstacles_3cm": 60, "push_180": v19_push}
    return {
        seed: {
            "seed": seed,
            "episodes_per_condition": N,
            "episode_seed_base": scorer.episode_seed_base(seed),
            "parts": list(scorer.PARTS),
            "proximity_m": scorer.PROXIMITY_M,
            "policies": {
                "v18": _policy(seed, "v18", 60, v18),
                "v20": _policy(seed, "v20", v20_box, v20),
                "v19": _policy(seed, "v19", 150, v19),
            },
        }
        for seed in scorer.SEEDS
    }


def test_clean_records_pass_provenance(tmp_path):
    assert scorer.check_provenance(_records(), tmp_path) == []


def test_provenance_refusals(tmp_path):
    records = _records()
    records[21]["episode_seed_base"] = 6_021_000
    records[22]["proximity_m"] = 0.01
    records[23]["policies"]["v19"]["checkpoint_sha256"] = "f" * 64
    records[24]["policies"]["v20"]["checkpoint_sha256"] = records[24]["policies"][
        "v18"
    ]["checkpoint_sha256"]
    del records[25]["policies"]["v20"]["box"]["records"][0]["3cm"][
        "first_proximity_step"
    ]
    problems = "\n".join(scorer.check_provenance(records, tmp_path))
    assert "seed 21: episode base" in problems
    assert "seed 22: proximity" in problems
    assert "seed 23 v19 checkpoint" in problems
    assert "seed 24: two policies share a checkpoint" in problems
    assert "seed 25 v20 box: no proximity record" in problems


def test_v20_adopted_when_every_rule_passes():
    scored = scorer.score_with_pairing(_records())
    assert scored["primary"] == {"wins": 5, "verdict": "holds"}
    assert scored["repeated_course"]["passes"]
    assert all(r["passes"] for r in scored["retention"].values())
    assert scored["adopt_v20"]
    assert scored["pairing"]["unmatched"] == []
    assert scored["pairing"]["result"] == {"primary": "holds", "adopt_v20": True}
    reported = scored["reported"]
    # v20 is 30 points below v19 on push_180 and 15 points below on the box.
    assert reported["push_falls_v20_minus_v19"]["push_180"]["points"] == -15.0
    assert reported["box_success_v20_minus_v19"]["points"] == -15.0


def test_retention_failure_blocks_adoption():
    scored = scorer.score(_records(v20_lift=60))
    assert not scored["retention"]["forced_lift"]["passes"]
    assert scored["retention"]["forced_lift"]["seeds_clearly_regressed"]
    assert not scored["adopt_v20"]


def test_unmatched_replay_is_scored_with_bounds():
    records = _records()
    arm = records[21]["policies"]["v20"]["box"]["records"][0]["3cm"]
    arm["approach_matched"] = False
    scored = scorer.score_with_pairing(records)
    assert scored["pairing"]["unmatched"] == [[21, "v20", 8_021_000]]
    assert scored["pairing"]["verdict_stable"]
    assert "treatment" not in arm


def test_unstable_verdict_is_unresolved():
    # Seed 22 has no win, so the primary holds at exactly 4 wins. Failing 40
    # unmatched v20 successes in seed 21 removes its win and flips the verdict.
    records = _records(v20_box=100)
    records[22]["policies"]["v20"]["box"]["records"] = copy.deepcopy(
        records[22]["policies"]["v18"]["box"]["records"]
    )
    rows = records[21]["policies"]["v20"]["box"]["records"]
    for row in rows[:40]:
        row["3cm"]["approach_matched"] = False
    scored = scorer.score_with_pairing(records)
    wins = scored["pairing"]["primary_wins"]
    assert wins["observed"] == 4 and wins["fail"] == 3
    assert not scored["pairing"]["verdict_stable"]
    assert scored["pairing"]["result"] == "unresolved"


@pytest.mark.parametrize(
    ("box", "flat", "proximity", "expected"),
    [
        ([b"a", b"b", b"x"], [b"a", b"b", b"c"], 3, True),
        ([b"a", b"x", b"c"], [b"a", b"b", b"c"], 3, False),
        ([b"a", b"b"], [b"a", b"b"], None, True),
        ([b"a", b"x"], [b"a", b"b"], None, False),
        ([b"a"], [b"a", b"b", b"c"], 3, False),
        ([b"x"], [b"a"], 1, True),
    ],
)
def test_proximity_pairing(box, flat, proximity, expected):
    assert evaluation.approach_matched(box, flat, proximity) is expected


def test_evaluator_registration():
    assert evaluation.registered_episode_base(21) == scorer.episode_seed_base(21)
    assert evaluation.PROXIMITY_M == scorer.PROXIMITY_M
    assert set(evaluation.POLICIES) == set(scorer.POLICIES)
    for key in scorer.POLICIES:
        assert evaluation.CONFIGS[key] == scorer.CONFIG_NAMES[key]
