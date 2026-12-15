"""The registered v22 scorer and the v22 evaluator's fixed protocol."""

from __future__ import annotations

import gzip
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import walker_v21_evaluation as v21_evaluation  # noqa: E402
import walker_v22_evaluation as evaluation  # noqa: E402
import walker_v22_score as scorer  # noqa: E402

N = scorer.EPISODES
ROOT = Path(__file__).resolve().parents[1]


def _course_row(seed, fell):
    box = {
        "bounds": [1.0, 1.2],
        "reached": 10,
        "cleared": None if fell else 20,
        "overlap": False,
        "contacts": {"toe_entry": 1} if fell else {},
    }
    return {
        "episode_seed": seed,
        "fell": fell,
        "forward_displacement": 3.0,
        "boxes": [box],
    }


def _rows(seed, condition, falls, displacement=10.0):
    first = scorer.episode_base(seed)
    if condition == scorer.COURSE:
        return [_course_row(first + j, j < falls) for j in range(N)]
    return [
        {
            "episode_seed": first + j,
            "fell": j < falls,
            "forward_displacement": displacement,
        }
        for j in range(N)
    ]


BASE = {
    "flat": 5,
    "uneven": 10,
    "push_180": 10,
    "push_strong": 60,
    "push_timing": 20,
    scorer.COURSE: 195,
    "forced_lift": 20,
}


def _records(teacher_course_wins=3, teacher_overrides=None):
    """v18/control/v21 teacher at BASE; teacher better on the course in some seeds."""
    records = {}
    for i, seed in enumerate(scorer.SEEDS):
        records[seed] = {}
        for policy in scorer.POLICIES:
            falls = dict(BASE)
            if policy == "teacher":
                if i < teacher_course_wins:
                    falls[scorer.COURSE] = 120
                falls.update((teacher_overrides or {}).get(seed, {}))
            records[seed][policy] = {
                c: _rows(seed, c, falls[c]) for c in scorer.CONDITIONS
            }
    return records


@pytest.mark.parametrize(
    ("wins", "verdict"),
    [(0, "refuted"), (1, "refuted"), (2, "inconclusive"), (3, "holds"), (5, "holds")],
)
def test_gate_verdict_thresholds(wins, verdict):
    assert scorer.gate_verdict(wins) == verdict


def test_teacher_with_three_course_wins_and_retention_is_adopted():
    result = scorer.score(_records(teacher_course_wins=3))
    assert result["primary"] == {"course_wins": [21, 22, 23], "verdict": "holds"}
    assert result["adopt_v22_teacher"] is True
    assert result["reported"]["control_would_pass_all"] is False
    tmc = result["reported"]["teacher_minus_control"][scorer.COURSE]
    assert tmc["points"] == pytest.approx(-37.5 * 3 / 5)


def test_two_course_wins_is_inconclusive_and_not_adopted():
    result = scorer.score(_records(teacher_course_wins=2))
    assert result["primary"]["verdict"] == "inconclusive"
    assert result["adopt_v22_teacher"] is False


def test_one_clearly_regressed_push_seed_blocks_adoption():
    result = scorer.score(
        _records(teacher_course_wins=5, teacher_overrides={25: {"push_strong": 110}})
    )
    retention = result["teacher"]["retention"]["push_strong"]
    assert retention["clearly_regressed"] == [25]
    assert retention["passes"] is False
    assert result["primary"]["verdict"] == "holds"
    assert result["adopt_v22_teacher"] is False


def test_flat_displacement_loss_in_two_seeds_fails_flat():
    records = _records(teacher_course_wins=5)
    for seed in (21, 22):
        records[seed]["teacher"]["flat"] = _rows(seed, "flat", 5, displacement=8.0)
    result = scorer.score(records)
    assert result["teacher"]["retention"]["flat"]["passing_seeds"] == [23, 24, 25]
    assert result["adopt_v22_teacher"] is False


def _hash(seed, policy):
    tag = f"{seed}{scorer.POLICIES.index(policy)}"
    return {"checkpoint_sha256": tag.ljust(64, "c"), "normalizer_sha256": "n" * 64}


def _write(directory, records, manifest_edit=None):
    manifest = {
        str(seed): {p: _hash(seed, p) for p in scorer.POLICIES} for seed in scorer.SEEDS
    }
    registered = {
        str(seed): {"v18": _hash(seed, "v18"), "teacher": _hash(seed, "v21_teacher")}
        for seed in scorer.SEEDS
    }
    if manifest_edit:
        manifest_edit(manifest)
    (directory / "checkpoints.json").write_text(json.dumps(manifest))
    for seed, policies in records.items():
        for policy, conditions in policies.items():
            entry = {
                "policy": policy,
                "seed": seed,
                "episode_seed_base": scorer.episode_base(seed),
                "episodes_per_condition": N,
                "provenance": manifest[str(seed)][policy],
                "conditions": {c: {"rows": rows} for c, rows in conditions.items()},
            }
            with gzip.open(directory / f"seed_{seed}_{policy}.json.gz", "wt") as out:
                json.dump(entry, out)
    return registered


def test_load_records_round_trip(tmp_path):
    records = _records()
    registered = _write(tmp_path, records)
    assert scorer.load_records(tmp_path, registered) == records


def test_load_records_rejects_an_unregistered_v18(tmp_path):
    def swap(manifest):
        manifest["23"]["v18"] = _hash(99, "v18")

    registered = _write(tmp_path, _records(), swap)
    with pytest.raises(ValueError, match="seed 23: v18 is not the registered"):
        scorer.load_records(tmp_path, registered)


def test_load_records_rejects_a_shared_checkpoint(tmp_path):
    def share(manifest):
        manifest["21"]["control"] = manifest["21"]["teacher"]

    registered = _write(tmp_path, _records(), share)
    with pytest.raises(ValueError, match="share a checkpoint"):
        scorer.load_records(tmp_path, registered)


def test_load_records_rejects_different_course_layouts(tmp_path):
    records = _records()
    records[22]["control"][scorer.COURSE][0]["boxes"][0]["bounds"] = [2.0, 2.2]
    registered = _write(tmp_path, records)
    with pytest.raises(ValueError, match="course bounds differ"):
        scorer.load_records(tmp_path, registered)


def test_registered_v21_manifest_digest(tmp_path, monkeypatch):
    monkeypatch.chdir(ROOT)
    registered = scorer.registered_hashes()
    assert set(registered["21"]) == {"v18", "control", "teacher"}
    tampered = tmp_path / "checkpoints.json"
    tampered.write_text(json.dumps(registered))
    with pytest.raises(ValueError, match="differs from the registered"):
        scorer.registered_hashes(tampered)


def test_evaluator_keeps_v21_protocol_on_a_fresh_block():
    assert evaluation.CONDITIONS == v21_evaluation.CONDITIONS
    assert evaluation.EPISODES == v21_evaluation.EPISODES == 200
    assert evaluation.episode_base(21) == 10_021_000
    assert evaluation.checkpoint("v21_teacher", 22) == v21_evaluation.checkpoint(
        "teacher", 22
    )
    assert evaluation.checkpoint("v18", 23) == v21_evaluation.checkpoint("v18", 23)
    assert "v22_teacher_obstacle_third_control" in str(
        evaluation.checkpoint("control", 24)
    )
