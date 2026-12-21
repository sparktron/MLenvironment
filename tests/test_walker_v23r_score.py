"""The registered v23 push_strong replication scorer and evaluator protocol."""

from __future__ import annotations

import gzip
import hashlib
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import walker_v23_evaluation as v23_evaluation  # noqa: E402
import walker_v23r_evaluation as evaluation  # noqa: E402
import walker_v23r_score as scorer  # noqa: E402

N = evaluation.EPISODES
ROOT = Path(__file__).resolve().parents[1]
BASE = {"push_180": 40, "push_strong": 160, "push_timing": 60}


def _rows(seed, falls):
    first = evaluation.episode_base(seed)
    return [
        {"episode_seed": first + j, "fell": j < falls, "forward_displacement": 5.0}
        for j in range(N)
    ]


def _records(weak_strong=None, teacher_strong=None):
    """weak_strong / teacher_strong: per-seed push_strong falls (v18 stays at BASE)."""
    records = {}
    for i, seed in enumerate(evaluation.SEEDS):
        records[seed] = {}
        for policy in evaluation.POLICIES:
            falls = dict(BASE)
            if policy == "weak_teacher" and weak_strong is not None:
                falls["push_strong"] = weak_strong[i]
            if policy == "teacher" and teacher_strong is not None:
                falls["push_strong"] = teacher_strong[i]
            records[seed][policy] = {
                c: _rows(seed, falls[c]) for c in evaluation.CONDITIONS
            }
    return records


def test_protocol_is_the_registered_one():
    assert evaluation.EPISODES == 400
    assert evaluation.CONDITIONS == ("push_180", "push_strong", "push_timing")
    assert evaluation.PRIMARY == "push_strong"
    assert evaluation.POLICIES == ("v18", "weak_teacher", "teacher")
    assert [evaluation.episode_base(s) for s in (21, 25)] == [12_021_000, 12_025_000]
    assert list(evaluation.SEEDS) == [21, 22, 23, 24, 25]


def test_episode_block_is_fresh():
    for seed in evaluation.SEEDS:
        block = set(
            range(evaluation.episode_base(seed), evaluation.episode_base(seed) + N)
        )
        old = v23_evaluation.episode_base(seed)
        assert not block & set(range(old, old + v23_evaluation.EPISODES + 502))


def test_checkpoints_are_v23s():
    for policy in evaluation.POLICIES:
        assert evaluation.checkpoint(policy, 21) == v23_evaluation.checkpoint(
            policy, 21
        )


def test_clear_replication_holds():
    result = scorer.score(_records(weak_strong=[110, 120, 130, 140, 150]))
    primary = result["primary"]
    assert primary["verdict"] == "holds"
    assert primary["seed_wins"] == [21, 22, 23, 24, 25]
    assert primary["difference"]["points"] == pytest.approx(-7.5)
    assert result["reported"]["ratio_to_original"] == pytest.approx(7.5 / 11.0)


def test_three_seed_wins_with_negative_ci_is_inconclusive():
    result = scorer.score(_records(weak_strong=[60, 60, 60, 160, 165]))
    assert result["primary"]["difference"]["ci95"][1] < 0
    assert result["primary"]["seed_wins"] == [21, 22, 23]
    assert result["primary"]["verdict"] == "inconclusive"


def test_no_difference_is_refuted():
    result = scorer.score(_records())
    assert result["primary"]["difference"]["points"] == 0
    assert result["primary"]["verdict"] == "refuted"


@pytest.mark.parametrize(
    ("points", "upper", "wins", "expected"),
    [
        (-5.0, -1.0, [21, 22, 23, 24], "holds"),
        (-5.0, -1.0, [21, 22, 23], "inconclusive"),
        (-1.0, 0.5, [21, 22, 23, 24, 25], "inconclusive"),
        (-0.5, 2.0, [21, 22, 23, 24, 25], "refuted"),
        (0.0, 1.0, [], "refuted"),
    ],
)
def test_verdict_thresholds(points, upper, wins, expected):
    pooled = {"points": points, "ci95": [points - 3, upper]}
    assert scorer.verdict(pooled, wins) == expected


def test_teacher_is_reported_not_judged():
    result = scorer.score(
        _records(weak_strong=[110] * 5, teacher_strong=[200, 200, 200, 200, 200])
    )
    assert result["primary"]["verdict"] == "holds"
    teacher = result["reported"]["teacher_minus_v18"]["push_strong"]
    assert teacher["points"] == pytest.approx(10.0)
    gap = result["reported"]["weak_teacher_minus_teacher"]["push_strong"]
    assert gap["points"] == pytest.approx(-22.5)


def _hash(seed, policy):
    tag = f"{seed}{evaluation.POLICIES.index(policy)}"
    return {"checkpoint_sha256": tag.ljust(64, "c"), "normalizer_sha256": "n" * 64}


def _write(directory, records, commit=lambda seed, policy: "abc"):
    registered = {
        str(seed): {p: _hash(seed, p) for p in evaluation.POLICIES}
        for seed in evaluation.SEEDS
    }
    for seed, policies in records.items():
        for policy, conditions in policies.items():
            entry = {
                "policy": policy,
                "seed": seed,
                "episode_seed_base": evaluation.episode_base(seed),
                "episodes_per_condition": N,
                "provenance": registered[str(seed)][policy],
                "code_commit": commit(seed, policy),
                "conditions": {c: {"rows": rows} for c, rows in conditions.items()},
            }
            with gzip.open(directory / f"seed_{seed}_{policy}.json.gz", "wt") as out:
                json.dump(entry, out)
    return registered


def test_load_records_round_trip(tmp_path):
    records = _records(weak_strong=[100] * 5)
    registered = _write(tmp_path, records)
    assert scorer.load_records(tmp_path, registered) == (records, "abc")


def test_load_records_rejects_an_unregistered_checkpoint(tmp_path):
    registered = _write(tmp_path, _records())
    registered["23"]["weak_teacher"] = _hash(99, "weak_teacher")
    with pytest.raises(ValueError, match="weak_teacher seed 23: provenance mismatch"):
        scorer.load_records(tmp_path, registered)


def test_load_records_rejects_mixed_commits(tmp_path):
    registered = _write(
        tmp_path, _records(), commit=lambda seed, policy: "def" if seed == 24 else "abc"
    )
    with pytest.raises(ValueError, match="different commits"):
        scorer.load_records(tmp_path, registered)


def test_load_records_rejects_the_wrong_episode_seeds(tmp_path):
    records = _records()
    records[22]["v18"]["push_180"][5]["episode_seed"] += 1
    registered = _write(tmp_path, records)
    with pytest.raises(ValueError, match="push_180 seed mismatch"):
        scorer.load_records(tmp_path, registered)


def test_registered_v23_manifest_digest(tmp_path, monkeypatch):
    monkeypatch.chdir(ROOT)
    data = scorer.V23_MANIFEST.read_bytes()
    assert hashlib.sha256(data).hexdigest() == scorer.V23_MANIFEST_SHA256
    manifest = scorer.registered_hashes()
    assert set(manifest["21"]) >= set(evaluation.POLICIES)
    tampered = tmp_path / "checkpoints.json"
    tampered.write_bytes(data + b" ")
    with pytest.raises(ValueError, match="differs from the registered"):
        scorer.registered_hashes(tampered)


def test_full_run_refuses_uncommitted_changes(monkeypatch):
    calls = []

    class Done:
        def __init__(self, stdout):
            self.stdout = stdout

    def fake_run(args, **kwargs):
        calls.append(args)
        return Done("abc123\n" if "rev-parse" in args else " M src/x.py\n")

    monkeypatch.setattr(evaluation.subprocess, "run", fake_run)
    with pytest.raises(RuntimeError, match="Uncommitted changes"):
        evaluation.code_commit()
    assert evaluation.code_commit(require_clean=False) == "abc123"
