"""Exercise the promotion checks against the archived matched panel."""

import gzip
import json
from pathlib import Path
from runpy import run_path
from shutil import copytree

import pytest

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "docs/experiments/phase3_robustness/followup"


@pytest.fixture
def score(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    return run_path(str(ROOT / "scripts/phase4_promotion.py"))["score"]


def _modify_report(root, name, change):
    path = root / name
    report = json.loads(gzip.decompress(path.read_bytes()))
    change(report)
    path.write_bytes(gzip.compress(json.dumps(report).encode(), mtime=0))


def test_archived_families_fail_overall_and_v24_passes_obstacles(score):
    results = score(REPORTS)
    v18, v23, v24 = (results["families"][family] for family in ("v18", "v23", "v24"))
    assert results["incumbent"] == "v23"
    assert results["training_seeds"] == list(range(21, 26))
    assert not v18["obstacles"]["passed"]
    assert not v23["obstacles"]["passed"]
    assert v24["obstacles"]["passed"]
    assert [v["push_450_n"]["survivors"] for v in (v18, v23, v24)] == [19, 16, 18]
    assert v24["push_450_n"]["training_seeds_below_floor"] == [21, 22, 23]
    assert v24["push_450_n"]["training_seeds_below_incumbent"] == [25]
    assert all(not v["passes_both_gates"] for v in (v18, v23, v24))


def test_candidate_promotes_at_push_floors_and_fails_below_obstacle_retention(
    score, tmp_path
):
    reports = copytree(REPORTS, tmp_path / "reports")

    def use_survivor_count(report, count):
        rows = report["walker"]["push_strong"]["checkpoint"]["rows"]
        for index, row in enumerate(rows):
            row["push"]["survived_window"] = index < count

    for seed, floor in zip(range(21, 26), (4, 4, 4, 6, 7), strict=True):
        _modify_report(
            reports,
            f"v24_seed{seed}.json.gz",
            lambda report, count=floor: use_survivor_count(report, count),
        )
    assert score(reports)["families"]["v24"]["passes_both_gates"]

    name = "v24_seed25.json.gz"
    _modify_report(reports, name, lambda report: use_survivor_count(report, 6))
    push = score(reports)["families"]["v24"]["push_450_n"]
    assert push["training_seeds_below_floor"] == []
    assert push["training_seeds_below_incumbent"] == [25]
    assert not push["passed"]
    _modify_report(reports, name, lambda report: use_survivor_count(report, 7))

    def lose_obstacle_passes(report):
        for name, case in report["walker"].items():
            if name.startswith("obstacles"):
                for row in case["checkpoint"]["rows"]:
                    row["walking_screen_passed"] = False

    _modify_report(reports, "v24_seed22.json.gz", lose_obstacle_passes)
    v24 = score(reports)["families"]["v24"]
    assert v24["obstacles"]["training_seed_distance_wins"] == 5
    assert not v24["obstacles"]["passed"]
    assert v24["push_450_n"]["passed"]
    assert not v24["passes_both_gates"]


def test_rejects_incomplete_or_unmatched_archived_panel(score, tmp_path):
    reports = copytree(REPORTS, tmp_path / "reports")

    def reorder_push_rows(report):
        report["walker"]["push_strong"]["checkpoint"]["rows"].reverse()

    name = "v23_seed23.json.gz"
    _modify_report(reports, name, reorder_push_rows)
    with pytest.raises(ValueError, match="unmatched evaluation panel"):
        score(reports)

    (reports / name).unlink()
    with pytest.raises(FileNotFoundError, match=name):
        score(reports)
