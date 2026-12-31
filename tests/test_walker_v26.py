"""The registered v26 configs, launcher, evaluator protocol and scorer.

The retention rules and block loading are v24's functions, covered in
test_walker_v24.py. These tests cover what v26 adds or wires differently.
"""

from __future__ import annotations

import gzip
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import walker_train_v26 as launcher  # noqa: E402
import walker_v23_evaluation as v23_evaluation  # noqa: E402
import walker_v24_evaluation as v24_evaluation  # noqa: E402
import walker_v25_evaluation as v25_evaluation  # noqa: E402
import walker_v26_evaluation as evaluation  # noqa: E402
import walker_v26_score as scorer  # noqa: E402
from rl_framework.core.config.config import (  # noqa: E402
    DEFAULT_CONFIG_DIR,
    load_config,
    to_container,
)
from rl_framework.core.training import sb3_runner  # noqa: E402
from walker_train_v25 import CONFIG as V25_CONFIG  # noqa: E402

N = 40  # keeps the synthetic records small; the real count is checked below
COURSE = evaluation.COURSE
SEEDS = list(evaluation.SEEDS)
FIRST, SECOND = evaluation.BLOCKS


def _config(name):
    return to_container(load_config(name, str(DEFAULT_CONFIG_DIR)))


# --- configs and launcher ---------------------------------------------------


@pytest.mark.parametrize(("arm", "force"), [("strong", 375.0), ("control", 180.0)])
def test_config_only_adds_the_second_push_group(arm, force):
    v25, v26 = _config(V25_CONFIG), _config(launcher.ARMS[arm])
    assert v26.pop("experiment_name") == launcher.ARMS[arm]
    v25.pop("experiment_name")
    assert v25["training"].pop("terrain_worker_counts") == [8, 4, 12]
    assert v26["training"].pop("terrain_worker_counts") == [8, 4, 4, 8]
    mix = v26["environment"]["terrain"]["mix"]
    extra, base = mix.pop(1), mix[0]
    assert extra["push_recovery"].pop("force") == force
    assert {**extra["push_recovery"], "force": 180.0} == base["push_recovery"]
    assert v26 == v25


@pytest.mark.parametrize(("arm", "force"), [("strong", 375.0), ("control", 180.0)])
def test_workers_get_the_registered_forces(monkeypatch, arm, force):
    terrains = []
    monkeypatch.setattr(
        sb3_runner,
        "_build_single_env",
        lambda cfg, **kwargs: terrains.append(cfg["terrain"]),
    )
    monkeypatch.setattr(sb3_runner, "_make_subproc_vec_env", lambda fns, cfg: None)
    paths = type("Paths", (), {"logs_dir": None})
    spec = type("Spec", (), {"build_train_vec_env": None})
    cfg = _config(launcher.ARMS[arm])
    sb3_runner.build_train_vec_env(cfg, paths, None, spec)
    forces = [t.get("push_recovery", {}).get("force") for t in terrains]
    assert forces == [180.0] * 8 + [force] * 4 + [None] * 12
    callback = launcher.push_teacher(Path("t.zip"), cfg)
    assert callback.terrains == [t["preset"] for t in terrains]


@pytest.mark.parametrize("arm", launcher.ARMS)
def test_launcher_resumes_v25_with_the_v18_teacher(monkeypatch, tmp_path, arm):
    seen = {}

    def fake_train(cfg, resume_from, extra_callbacks):
        seen.update(cfg=cfg, resume=resume_from, callback=extra_callbacks[0])

    teacher = v23_evaluation.checkpoint("v18", 22)
    monkeypatch.setattr(launcher, "hashes", lambda path: str(path))
    resume = v25_evaluation.checkpoint("v25", 22)
    registered = {"22": {"v25": str(resume)}}
    monkeypatch.setattr(launcher, "registered_hashes", lambda: registered)
    monkeypatch.setattr(launcher, "v24_sources", lambda seed: ("v23", teacher))
    monkeypatch.setattr(launcher, "train", fake_train)
    monkeypatch.setattr(launcher, "code_commit", lambda require_clean: "abc")
    monkeypatch.setattr(launcher, "check_training_code", lambda commit, allowed: None)
    argv = ["x", "--seed", "22", "--arm", arm, "--smoke-dir", str(tmp_path)]
    monkeypatch.setattr(sys, "argv", argv)
    launcher.main()
    callback = seen["callback"]
    assert (seen["resume"], callback.source) == (resume, teacher)
    assert callback.use_teacher and callback.updates_per_rollout == 1
    assert callback.push_workers == 8
    assert seen["cfg"]["experiment_name"] == launcher.ARMS[arm]
    assert seen["cfg"]["seed"] == seen["cfg"]["environment"]["seed"] == 22

    registered["22"]["v25"] = "other"
    with pytest.raises(ValueError, match="v25 is not the registered model"):
        launcher.main()


def test_v25_manifest_is_the_pinned_one():
    assert set(launcher.registered_hashes()) == {str(seed) for seed in SEEDS}


# --- evaluator protocol -----------------------------------------------------


def test_protocol_is_the_registered_one():
    assert evaluation.EPISODES == 400
    assert evaluation.BLOCKS == (17_000_000, 18_000_000)
    assert evaluation.POLICIES == ("v25", "v26_control", "v26")
    assert evaluation.CONDITIONS == v24_evaluation.CONDITIONS
    assert evaluation.SURVIVAL_SEEDS[0] == 40_001
    assert evaluation.SURVIVAL_SEEDS[-1] == 40_200
    assert len(evaluation.SURVIVAL_SEEDS) == 200
    assert not set(evaluation.SURVIVAL_SEEDS) & set(evaluation.SURVIVAL_SMOKE_SEEDS)
    push = evaluation.SURVIVAL_TERRAIN["push_recovery"]
    assert (push["force"], push["start_step"]) == (450.0, 400)


def test_each_policy_reads_its_own_checkpoint():
    assert evaluation.checkpoint("v25", 21) == v25_evaluation.checkpoint("v25", 21)
    names = [evaluation.checkpoint(p, 21).parts[1] for p in ("v26", "v26_control")]
    assert names == [launcher.ARMS["strong"], launcher.ARMS["control"]]


@pytest.mark.parametrize("policy", evaluation.POLICIES)
def test_cli_evaluates_the_requested_policy(monkeypatch, tmp_path, policy):
    calls = []

    def record(*args, **kwargs):
        calls.append((*args, *kwargs.values()))
        return {}

    monkeypatch.setattr(evaluation, "evaluate", record)
    monkeypatch.setattr(evaluation, "evaluate_survival", record)
    monkeypatch.setattr(evaluation, "code_commit", lambda require_clean: "abc")
    for kind in (["--block", str(FIRST)], ["--survival"]):
        argv = ["x", *kind, "--seed", "23", "--policy", policy]
        monkeypatch.setattr(sys, "argv", [*argv, "--out-dir", str(tmp_path)])
        evaluation.main()
    path = evaluation.checkpoint(policy, 23)
    config = evaluation.SOURCES[policy][0]
    assert calls == [
        (policy, 23, 400, 17_023_000, path, config),
        (policy, 23, evaluation.SURVIVAL_SEEDS, path),
    ]
    assert (tmp_path / f"seed_23_{policy}_17M.json.gz").exists()
    assert (tmp_path / f"seed_23_{policy}_450N.json.gz").exists()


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


def _blocks(boxes=3, falls=None):
    """v26's boxes cleared and falls; the other policies clear 3 and fall 8."""
    falls = falls or {}
    return {
        block: {
            seed: {
                policy: {
                    c: _rows(
                        seed,
                        block,
                        c,
                        falls.get(c, 8) if policy == "v26" else 8,
                        boxes if policy == "v26" else 3,
                    )
                    for c in evaluation.CONDITIONS
                }
                for policy in evaluation.POLICIES
            }
            for seed in SEEDS
        }
        for block in evaluation.BLOCKS
    }


def _survival(v26=(140,) * 5, control=(100,) * 5):
    """Survivors out of 200 per seed; v25 always has 100."""
    counts = {"v25": (100,) * 5, "v26_control": control, "v26": v26}
    return {
        seed: {
            policy: [
                {
                    "seed": s,
                    # Failures alternate between a late fall and no push at all.
                    "push": {
                        "push_step": 401 if j < counts[policy][i] or j % 2 else None,
                        "survived_window": True
                        if j < counts[policy][i]
                        else (False if j % 2 else None),
                    },
                }
                for j, s in enumerate(evaluation.SURVIVAL_SEEDS)
            ]
            for policy in evaluation.POLICIES
        }
        for i, seed in enumerate(SEEDS)
    }


@pytest.fixture(scope="module")
def equal_blocks():
    return _blocks()


def test_passing_result_adopts_v26(equal_blocks):
    result = scorer.score(equal_blocks, _survival())
    assert result["primary"]["verdict"] == "holds"
    assert result["primary"]["pooled"]["points"] == pytest.approx(20.0)
    assert result["force_credit"]["credited"] is True
    assert set(result["retention"]) == {
        *evaluation.CONDITIONS,
        "boxes_cleared",
    }
    assert result["adopt_v26"] is True
    counts = result["reported"]["survivors_450N"][21]["v25"]
    assert counts == {"survived": 100, "fell_before_push": 50, "episodes": 200}
    json.dumps(result, allow_nan=False)


@pytest.mark.parametrize(
    ("v26", "verdict"),
    [
        ((130,) * 5, "holds"),  # exactly +15 points
        ((129,) * 5, "inconclusive"),  # every seed wins, below the floor
        ((150, 150, 150, 100, 100), "holds"),
        ((180, 180, 100, 100, 100), "inconclusive"),  # two wins
        ((200, 200, 200, 200, 80), "inconclusive"),  # a seed loses
        ((200, 100, 100, 100, 100), "refuted"),  # one win
        ((120, 120, 120, 20, 20), "refuted"),  # three wins, pooled below 0
    ],
)
def test_primary_gate(v26, verdict):
    assert scorer.survival_gate(_survival(v26=v26))["verdict"] == verdict


@pytest.mark.parametrize(
    ("control", "credited"),
    [
        ((140,) * 5, False),
        ((100, 100, 100, 100, 150), True),
        ((80, 80, 80, 140, 140), False),  # three positive seeds
    ],
)
def test_force_credit_needs_four_positive_seeds(control, credited):
    assert scorer.force_credit(_survival(control=control))["credited"] is credited


def test_missing_force_credit_does_not_block_adoption(equal_blocks):
    result = scorer.score(equal_blocks, _survival(control=(140,) * 5))
    assert result["force_credit"]["credited"] is False
    assert result["adopt_v26"] is True


@pytest.mark.parametrize(
    ("change", "failing"),
    [
        ({"falls": {"flat": 14}}, "flat"),
        ({"falls": {"push_strong": 14}}, "push_strong"),
        ({"falls": {COURSE: 14}}, COURSE),
        ({"boxes": 2}, "boxes_cleared"),
    ],
)
def test_regressions_block_adoption(change, failing):
    result = scorer.score(_blocks(**change), _survival())
    assert result["primary"]["verdict"] == "holds"
    failed = [k for k, check in result["retention"].items() if not check["passes"]]
    assert failed == [failing]
    assert result["adopt_v26"] is False


# --- loading ----------------------------------------------------------------


def _hash(seed, policy):
    return {"checkpoint_sha256": f"{seed}{policy}", "normalizer_sha256": "n"}


def _manifest():
    return {str(s): {p: _hash(s, p) for p in evaluation.POLICIES} for s in SEEDS}


def _write_survival(directory, survival, manifest, **changes):
    for seed, policies in survival.items():
        for policy, rows in policies.items():
            entry = {
                "policy": policy,
                "seed": seed,
                "terrain": evaluation.SURVIVAL_TERRAIN,
                "provenance": manifest[str(seed)][policy],
                "code_commit": "abc",
                "rows": rows,
                **changes,
            }
            name = evaluation.survival_name(seed, policy)
            with gzip.open(directory / name, "wt", compresslevel=1) as out:
                json.dump(entry, out)


def test_load_records_round_trip(monkeypatch, tmp_path, equal_blocks):
    monkeypatch.setattr(evaluation, "EPISODES", N)
    manifest, survival = _manifest(), _survival()
    (tmp_path / "checkpoints.json").write_text(json.dumps(manifest))
    for block, seeds in equal_blocks.items():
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
                with gzip.open(tmp_path / name, "wt", compresslevel=1) as out:
                    json.dump(entry, out)
    _write_survival(tmp_path, survival, manifest)
    loaded = scorer.load_records(tmp_path, manifest)
    assert loaded == (equal_blocks, survival, "abc")


def test_survival_records_must_match_the_protocol(tmp_path):
    manifest, survival = _manifest(), _survival()
    _write_survival(tmp_path, survival, manifest)
    with pytest.raises(ValueError, match="provenance mismatch"):
        scorer.read_survival(tmp_path, manifest, "another commit")
    _write_survival(tmp_path, survival, manifest, terrain={"preset": "flat"})
    with pytest.raises(ValueError, match="provenance mismatch"):
        scorer.read_survival(tmp_path, manifest, "abc")
    survival[23]["v26"].pop()
    _write_survival(tmp_path, survival, manifest)
    with pytest.raises(ValueError, match="seed_23_v26_450N.*seed mismatch"):
        scorer.read_survival(tmp_path, manifest, "abc")


def test_manifest_checks():
    manifest, registered = _manifest(), _manifest()
    scorer.check_manifest(manifest, registered)
    registered["23"]["v25"]["checkpoint_sha256"] = "other"
    with pytest.raises(ValueError, match="seed 23: v25 is not the registered"):
        scorer.check_manifest(manifest, registered)
    manifest["21"]["v26"] = manifest["21"]["v26_control"]
    with pytest.raises(ValueError, match="share a checkpoint"):
        scorer.check_manifest(manifest, _manifest())
