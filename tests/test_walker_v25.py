"""The registered v25 config, launcher, evaluator protocol and scorer.

The course gate and retention rules are v24's functions, covered in
test_walker_v24.py. These tests cover what v25 adds or wires differently.
"""

from __future__ import annotations

import gzip
import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import walker_train_v25 as launcher  # noqa: E402
import walker_v23_evaluation as v23_evaluation  # noqa: E402
import walker_v24_evaluation as v24_evaluation  # noqa: E402
import walker_v25_evaluation as evaluation  # noqa: E402
import walker_v25_score as scorer  # noqa: E402
from rl_framework.core.config.config import (  # noqa: E402
    DEFAULT_CONFIG_DIR,
    load_config,
    to_container,
)
from walker_train_v22 import CONFIG as V22_CONFIG  # noqa: E402

N = 40  # keeps the synthetic records small; the real count is checked below
COURSE = evaluation.COURSE
SEEDS = list(evaluation.SEEDS)
FIRST, SECOND = evaluation.BLOCKS


@pytest.fixture
def small(monkeypatch):
    monkeypatch.setattr(evaluation, "EPISODES", N)


def _config(name):
    return to_container(load_config(name, str(DEFAULT_CONFIG_DIR)))


# --- config and launcher ----------------------------------------------------


def test_config_changes_only_the_worker_counts():
    v24, v25 = _config(V22_CONFIG), _config(launcher.CONFIG)
    assert v25["experiment_name"] == launcher.EXPERIMENT
    assert v24["training"].pop("terrain_worker_counts") == [8, 8, 8]
    assert v25["training"].pop("terrain_worker_counts") == [8, 4, 12]
    v24.pop("experiment_name")
    v25.pop("experiment_name")
    assert v25 == v24


def test_launcher_resumes_v23_with_the_v18_teacher(monkeypatch, tmp_path):
    seen = {}

    def fake_train(cfg, resume_from, extra_callbacks):
        seen.update(cfg=cfg, resume=resume_from, callback=extra_callbacks[0])

    resume = v23_evaluation.checkpoint("weak_teacher", 22)
    teacher = v23_evaluation.checkpoint("v18", 22)
    monkeypatch.setattr(launcher, "sources", lambda seed: (resume, teacher))
    monkeypatch.setattr(launcher, "check_training_code", lambda: None)
    monkeypatch.setattr(launcher, "train", fake_train)
    monkeypatch.setattr(launcher, "code_commit", lambda require_clean: "abc")
    monkeypatch.setattr(
        sys, "argv", ["x", "--seed", "22", "--smoke-dir", str(tmp_path)]
    )
    launcher.main()
    callback = seen["callback"]
    assert (seen["resume"], callback.source) == (resume, teacher)
    assert callback.use_teacher and callback.updates_per_rollout == 1
    assert callback.push_workers == 8
    assert callback.terrains == (
        ["push_recovery"] * 8 + ["uneven"] * 4 + ["obstacles"] * 12
    )
    assert seen["cfg"]["seed"] == seen["cfg"]["environment"]["seed"] == 22


@pytest.mark.parametrize(
    ("changed", "allowed"),
    [
        ("", True),
        (launcher.CONFIG_FILE, True),
        (f"{launcher.CONFIG_FILE}\nsrc/rl_framework/plugins.py", False),
    ],
)
def test_launcher_refuses_changed_training_code(monkeypatch, changed, allowed):
    monkeypatch.setattr(
        subprocess, "run", lambda *a, **k: SimpleNamespace(stdout=changed)
    )
    if allowed:
        launcher.check_training_code()
    else:
        with pytest.raises(RuntimeError, match="plugins.py"):
            launcher.check_training_code()


# --- evaluator protocol -----------------------------------------------------


def test_protocol_is_the_registered_one():
    assert evaluation.EPISODES == 400
    assert evaluation.BLOCKS == (15_000_000, 16_000_000)
    assert evaluation.POLICIES == ("v23", "v24", "v25")
    assert evaluation.CONDITIONS == v24_evaluation.CONDITIONS
    assert evaluation.episode_base(25, SECOND) == 16_025_000
    # Smoke episodes start past every registered episode of the block.
    assert evaluation.EPISODES <= 500


def test_each_policy_reads_its_own_checkpoint():
    assert evaluation.checkpoint("v25", 21).parts[1] == launcher.EXPERIMENT
    for policy in ("v23", "v24"):
        assert evaluation.checkpoint(policy, 21) == v24_evaluation.checkpoint(
            policy, 21
        )


@pytest.mark.parametrize("policy", evaluation.POLICIES)
def test_cli_evaluates_the_requested_policy(monkeypatch, tmp_path, policy):
    calls = []

    def fake_evaluate(*args, config):
        calls.append((*args, config))
        return {}

    monkeypatch.setattr(evaluation, "evaluate", fake_evaluate)
    monkeypatch.setattr(evaluation, "code_commit", lambda require_clean: "abc")
    argv = ["x", "--seed", "23", "--policy", policy, "--block", str(FIRST)]
    monkeypatch.setattr(sys, "argv", [*argv, "--out-dir", str(tmp_path)])
    evaluation.main()
    path = evaluation.checkpoint(policy, 23)
    config = evaluation.SOURCES[policy][0]
    assert calls == [(policy, 23, 400, 15_023_000, path, config)]
    assert (tmp_path / f"seed_23_{policy}_15M.json.gz").exists()


# --- scorer -----------------------------------------------------------------


def _rows(seed, block, condition, falls, boxes):
    first = evaluation.episode_base(seed, block)
    rows = []
    for j in range(N):
        row = {
            "episode_seed": first + j,
            "fell": j < falls,
            "forward_displacement": 5.0,
        }
        if condition == COURSE:
            row["boxes"] = [
                {
                    "bounds": [k + 1.0, k + 1.2],
                    "reached": 1 if k <= boxes else None,
                    "cleared": 1 if k < boxes else None,
                    "overlap": False,
                    "contacts": {},
                }
                for k in range(8)
            ]
        rows.append(row)
    return rows


def _blocks(v25=(4,) * 5, v24=(3,) * 5, falls=None):
    """Boxes cleared per seed (v23 clears 2) and v25's falls per condition."""
    boxes = {"v23": (2,) * 5, "v24": v24, "v25": v25}
    falls = falls or {}
    return {
        block: {
            seed: {
                policy: {
                    c: _rows(
                        seed,
                        block,
                        c,
                        falls.get(c, 8) if policy == "v25" else 8,
                        boxes[policy][i],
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


def test_gate_is_against_v23_and_credit_against_v24():
    result = scorer.score(_blocks())
    assert result["primary"]["verdict"] == "holds"
    assert result["primary"]["pooled"]["boxes"] == pytest.approx(2.0)
    assert result["mix_credit"]["pooled"]["boxes"] == pytest.approx(1.0)
    assert result["mix_credit"]["credited"] is True
    assert result["adopt_v25"] is True
    assert set(result["reported"]) == {
        "v25_minus_v23",
        "v25_minus_v24",
        "v24_minus_v23",
        "course_pooled",
    }
    json.dumps(result, allow_nan=False)


def test_missing_mix_credit_does_not_block_adoption():
    result = _decide(_blocks(v24=(4,) * 5))
    assert result["mix_credit"]["credited"] is False
    assert result["adopt_v25"] is True


@pytest.mark.parametrize(
    ("v25", "positive", "credited"),
    [
        ((5, 5, 5, 5, 3), 4, True),
        ((6, 6, 6, 3, 3), 3, False),
    ],
)
def test_mix_credit_needs_four_positive_seeds(v25, positive, credited):
    credit = scorer.mix_credit(scorer.merge(_blocks(v25=v25)))
    assert credit["pooled"]["ci95"][0] > 0
    assert len(credit["positive_seeds"]) == positive
    assert credit["credited"] is credited


def test_mix_credit_alone_does_not_adopt():
    result = _decide(_blocks(v25=(2,) * 5, v24=(1,) * 5))
    assert result["mix_credit"]["credited"] is True
    assert result["primary"]["verdict"] == "refuted"
    assert result["adopt_v25"] is False


@pytest.mark.parametrize("condition", ["flat", "uneven", "push_strong"])
def test_v25_regressions_block_adoption(condition):
    result = _decide(_blocks(falls={condition: 14}))
    assert result["primary"]["verdict"] == "holds"
    assert result["retention"][condition]["passes"] is False
    assert result["adopt_v25"] is False


# --- loading ----------------------------------------------------------------


def _hash(seed, policy):
    return {"checkpoint_sha256": f"{seed}{policy}", "normalizer_sha256": "n"}


def _write(directory, blocks):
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
                    "code_commit": "abc",
                    "conditions": {c: {"rows": r} for c, r in conditions.items()},
                }
                name = evaluation.output_name(seed, policy, block)
                with gzip.open(directory / name, "wt", compresslevel=1) as out:
                    json.dump(entry, out)
    return manifest


def test_load_records_round_trip(small, tmp_path):
    blocks = _blocks()
    registered = _write(tmp_path, blocks)
    assert scorer.load_records(tmp_path, registered) == (blocks, "abc")


def test_load_records_requires_the_registered_episode_count(tmp_path):
    registered = _write(tmp_path, _blocks())
    with pytest.raises(ValueError, match="provenance mismatch"):
        scorer.load_records(tmp_path, registered)


@pytest.mark.parametrize("policy", ["v23", "v24"])
def test_manifest_rejects_an_unregistered_reference(policy):
    manifest = {str(s): {p: _hash(s, p) for p in evaluation.POLICIES} for s in SEEDS}
    registered = json.loads(json.dumps(manifest))
    scorer.check_manifest(manifest, registered)
    registered["23"][policy]["checkpoint_sha256"] = "other"
    with pytest.raises(ValueError, match=f"seed 23: {policy} is not the registered"):
        scorer.check_manifest(manifest, registered)


def test_manifest_rejects_a_shared_checkpoint():
    manifest = {str(s): {p: _hash(s, p) for p in evaluation.POLICIES} for s in SEEDS}
    registered = json.loads(json.dumps(manifest))
    manifest["21"]["v25"] = manifest["21"]["v24"]
    with pytest.raises(ValueError, match="share a checkpoint"):
        scorer.check_manifest(manifest, registered)


def test_v24_manifest_is_the_pinned_one():
    root = Path(__file__).resolve().parents[1]
    registered = scorer.registered_hashes(root / scorer.V24_MANIFEST)
    assert set(registered) == {str(seed) for seed in SEEDS}
