"""The registered v24 launcher, evaluator protocol and scorer."""

from __future__ import annotations

import gzip
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import walker_train_v24 as launcher  # noqa: E402
import walker_v23_evaluation as v23_evaluation  # noqa: E402
import walker_v24_evaluation as evaluation  # noqa: E402
import walker_v24_score as scorer  # noqa: E402

N = evaluation.EPISODES
COURSE = evaluation.COURSE
SEEDS = list(evaluation.SEEDS)
FIRST, SECOND = evaluation.BLOCKS
BASE_BOXES = 2


# --- launcher ---------------------------------------------------------------


def _fake_hashes(path):
    return {"checkpoint_sha256": str(path), "normalizer_sha256": "n"}


def _registered():
    return {
        str(seed): {
            policy: _fake_hashes(v23_evaluation.checkpoint(policy, seed))
            for policy in ("v18", "weak_teacher")
        }
        for seed in SEEDS
    }


def test_launcher_resumes_v23_but_keeps_v18_as_teacher(monkeypatch, tmp_path):
    seen = {}

    def fake_train(cfg, resume_from, extra_callbacks):
        seen.update(cfg=cfg, resume=resume_from, callback=extra_callbacks[0])

    monkeypatch.setattr(launcher, "hashes", _fake_hashes)
    monkeypatch.setattr(launcher, "registered_hashes", _registered)
    monkeypatch.setattr(launcher, "train", fake_train)
    monkeypatch.setattr(launcher, "code_commit", lambda require_clean: "abc")
    monkeypatch.setattr(
        sys, "argv", ["x", "--seed", "22", "--smoke-dir", str(tmp_path)]
    )
    launcher.main()
    assert seen["resume"] == v23_evaluation.checkpoint("weak_teacher", 22)
    assert seen["callback"].source == v23_evaluation.checkpoint("v18", 22)
    assert seen["callback"].source != seen["resume"]
    assert seen["callback"].use_teacher
    assert seen["callback"].updates_per_rollout == 1
    assert seen["cfg"]["experiment_name"] == launcher.EXPERIMENT
    assert seen["cfg"]["seed"] == seen["cfg"]["environment"]["seed"] == 22
    assert seen["cfg"]["training"]["terrain_worker_counts"] == [8, 8, 8]


@pytest.mark.parametrize("policy", ["v18", "weak_teacher"])
def test_launcher_rejects_an_unregistered_source(monkeypatch, policy):
    registered = _registered()
    registered["21"][policy]["checkpoint_sha256"] = "other"
    monkeypatch.setattr(launcher, "hashes", _fake_hashes)
    monkeypatch.setattr(launcher, "registered_hashes", lambda: registered)
    with pytest.raises(ValueError, match=f"{policy} is not the registered model"):
        launcher.sources(21)


# --- evaluator protocol -----------------------------------------------------


def test_protocol_is_the_registered_one():
    assert evaluation.EPISODES == 200
    assert evaluation.BLOCKS == (13_000_000, 14_000_000)
    assert evaluation.POLICIES == ("v18", "v23", "v24")
    assert evaluation.CONDITIONS == v23_evaluation.CONDITIONS
    assert SEEDS == [21, 22, 23, 24, 25]
    assert evaluation.episode_base(21, FIRST) == 13_021_000
    assert evaluation.episode_base(25, SECOND) == 14_025_000


def test_v24_is_read_from_the_launcher_output():
    assert evaluation.checkpoint("v24", 21).parts[1] == launcher.EXPERIMENT
    assert evaluation.checkpoint("v23", 21) == v23_evaluation.checkpoint(
        "weak_teacher", 21
    )


def test_registered_rule_constants():
    assert (scorer.MIN_SEED_WINS, scorer.MIN_BOXES, scorer.MAX_FALL_INCREASE) == (
        3,
        0.3,
        5.0,
    )
    assert set(scorer.RETENTION) == {
        "push_180",
        "push_strong",
        "push_timing",
        "uneven",
        "forced_lift",
        COURSE,
    }


# --- scorer -----------------------------------------------------------------


def _rows(seed, block, condition, falls, boxes, displacement):
    first = evaluation.episode_base(seed, block)
    rows = []
    for j in range(N):
        row = {
            "episode_seed": first + j,
            "fell": j < falls,
            "forward_displacement": displacement,
        }
        if condition == COURSE:
            # Vary by episode so the bootstrap intervals are not degenerate.
            cleared = boxes + (j % 2)
            row["boxes"] = [
                {
                    "bounds": [k + 1.0, k + 1.2],
                    "reached": 1 if k <= cleared else None,
                    "cleared": 1 if k < cleared else None,
                    "overlap": False,
                    "contacts": {},
                }
                for k in range(8)
            ]
        rows.append(row)
    return rows


def _blocks(gain=(1, 1, 1, 1, 1), second_gain=None, falls=None, displacement=None):
    """v24's extra boxes per seed, its falls and flat displacement overrides."""
    falls, displacement = falls or {}, displacement or {}
    gains = {FIRST: gain, SECOND: gain if second_gain is None else second_gain}
    return {
        block: {
            seed: {
                policy: {
                    c: _rows(
                        seed,
                        block,
                        c,
                        falls.get((seed, c), 40) if policy == "v24" else 40,
                        BASE_BOXES + (gains[block][i] if policy == "v24" else 0),
                        displacement.get(seed, 5.0) if policy == "v24" else 5.0,
                    )
                    for c in evaluation.CONDITIONS
                }
                for policy in evaluation.POLICIES
            }
            for i, seed in enumerate(SEEDS)
        }
        for block in evaluation.BLOCKS
    }


def _decide(blocks):
    records = scorer.merge(blocks)
    return scorer.decide(blocks, records, scorer.per_seed_scores(records))


def test_clear_gain_holds_and_adopts():
    result = scorer.score(_blocks())
    assert result["primary"]["verdict"] == "holds"
    assert result["primary"]["pooled"]["boxes"] == pytest.approx(1.0)
    assert result["primary"]["seed_wins"] == SEEDS
    assert result["adopt_v24"] is True
    reported = result["reported"]["v24_minus_v18"]["per_block"][SECOND]
    assert reported["boxes_cleared"]["boxes"] == pytest.approx(1.0)
    assert len(result["per_seed"]) == 5


def test_no_change_is_refuted():
    result = _decide(_blocks(gain=(0,) * 5))
    assert result["primary"]["verdict"] == "refuted"
    assert result["adopt_v24"] is False


def test_a_losing_seed_makes_the_gate_inconclusive():
    result = _decide(_blocks(gain=(2, 2, 2, 2, -1)))
    assert result["primary"]["seed_losses"] == [25]
    assert result["primary"]["verdict"] == "inconclusive"


def test_a_gain_in_one_block_only_is_inconclusive():
    result = _decide(_blocks(gain=(2,) * 5, second_gain=(0,) * 5))
    assert result["primary"]["seed_wins"] == SEEDS
    assert result["primary"]["pooled"]["boxes"] == pytest.approx(1.0)
    assert result["primary"]["verdict"] == "inconclusive"


@pytest.mark.parametrize(
    ("wins", "losses", "pooled", "by_block", "expected"),
    [
        ([21, 22, 23], [], 0.3, [0.1, 0.5], "holds"),
        ([21, 22, 23], [], 0.29, [0.1, 0.5], "inconclusive"),
        ([21, 22, 23], [24], 0.5, [0.5, 0.5], "inconclusive"),
        ([21, 22, 23], [], 0.5, [1.0, 0.0], "inconclusive"),
        ([21, 22], [], 0.9, [0.9, 0.9], "inconclusive"),
        ([21], [], 0.9, [0.9, 0.9], "refuted"),
        ([21, 22, 23], [24, 25], 0.0, [0.1, -0.1], "refuted"),
    ],
)
def test_gate_thresholds(wins, losses, pooled, by_block, expected):
    assert scorer.gate_verdict(wins, losses, pooled, by_block) == expected


@pytest.mark.parametrize("condition", scorer.RETENTION)
def test_each_retention_condition_blocks_adoption(condition):
    result = _decide(_blocks(falls={(s, condition): 56 for s in SEEDS}))
    check = result["retention"][condition]
    assert check["difference"]["points"] == pytest.approx(8.0)
    assert check["passes"] is False
    assert result["primary"]["verdict"] == "holds"
    assert result["adopt_v24"] is False


def test_one_clearly_regressed_seed_blocks_adoption():
    falls = {(s, "push_strong"): 20 for s in SEEDS} | {(23, "push_strong"): 90}
    check = _decide(_blocks(falls=falls))["retention"]["push_strong"]
    assert check["difference"]["ci95"][1] <= 5
    assert check["clearly_regressed"] == [23]
    assert check["passes"] is False


def test_flat_rule_uses_the_full_episode_count():
    # +16 falls per 200 is +8 points and passes; +24 is +12 and fails.
    ok = _decide(_blocks(falls={(s, "flat"): 56 for s in SEEDS}))
    assert ok["retention"]["flat"]["passes"] is True
    bad = _decide(_blocks(falls={(s, "flat"): 64 for s in (21, 22)}))
    assert bad["retention"]["flat"]["passing_seeds"] == [23, 24, 25]
    assert bad["retention"]["flat"]["passes"] is False


def test_flat_displacement_loss_fails_the_seed():
    result = _decide(_blocks(displacement={21: 4.4, 22: 4.4}))
    assert result["retention"]["flat"]["passing_seeds"] == [23, 24, 25]


# --- loading ----------------------------------------------------------------


def _hash(seed, policy):
    tag = f"{seed}{evaluation.POLICIES.index(policy)}"
    return {"checkpoint_sha256": tag.ljust(64, "c"), "normalizer_sha256": "n" * 64}


def _write(directory, blocks, commit=lambda seed, policy, block: "abc"):
    manifest = {str(s): {p: _hash(s, p) for p in evaluation.POLICIES} for s in SEEDS}
    (directory / "checkpoints.json").write_text(json.dumps(manifest))
    for block, seeds in blocks.items():
        for seed, policies in seeds.items():
            for policy, conditions in policies.items():
                entry = {
                    "policy": policy,
                    "seed": seed,
                    "episode_seed_base": evaluation.episode_base(seed, block),
                    "episodes_per_condition": N,
                    "provenance": manifest[str(seed)][policy],
                    "code_commit": commit(seed, policy, block),
                    "conditions": {c: {"rows": r} for c, r in conditions.items()},
                }
                name = evaluation.output_name(seed, policy, block)
                with gzip.open(directory / name, "wt", compresslevel=1) as out:
                    json.dump(entry, out)
    return {
        str(s): {"v18": _hash(s, "v18"), "weak_teacher": _hash(s, "v23")} for s in SEEDS
    }


def test_load_records_round_trip(tmp_path):
    blocks = _blocks()
    registered = _write(tmp_path, blocks)
    assert scorer.load_records(tmp_path, registered) == (blocks, "abc")


def test_load_records_rejects_an_unregistered_reference(tmp_path):
    registered = _write(tmp_path, _blocks())
    registered["23"]["weak_teacher"] = _hash(99, "v23")
    with pytest.raises(ValueError, match="seed 23: v23 is not the registered"):
        scorer.load_records(tmp_path, registered)


def test_load_records_rejects_mixed_commits(tmp_path):
    registered = _write(
        tmp_path, _blocks(), lambda s, p, block: "def" if block == SECOND else "abc"
    )
    with pytest.raises(ValueError, match="different commits"):
        scorer.load_records(tmp_path, registered)


def test_load_records_rejects_wrong_episode_seeds(tmp_path):
    blocks = _blocks()
    blocks[SECOND][22]["v24"]["uneven"][5]["episode_seed"] += 1
    with pytest.raises(ValueError, match="uneven seed mismatch"):
        scorer.load_records(tmp_path, _write(tmp_path, blocks))


def test_load_records_rejects_different_course_layouts(tmp_path):
    blocks = _blocks()
    blocks[FIRST][24]["v24"][COURSE][0]["boxes"][0]["bounds"] = [2.0, 2.3]
    with pytest.raises(ValueError, match="course bounds differ"):
        scorer.load_records(tmp_path, _write(tmp_path, blocks))


def test_manifest_rejects_a_shared_checkpoint():
    manifest = {str(s): {p: _hash(s, p) for p in evaluation.POLICIES} for s in SEEDS}
    registered = {
        s: {"v18": e["v18"], "weak_teacher": e["v23"]} for s, e in manifest.items()
    }
    scorer.check_manifest(manifest, registered)
    manifest["21"]["v24"] = manifest["21"]["v23"]
    with pytest.raises(ValueError, match="share a checkpoint"):
        scorer.check_manifest(manifest, registered)
