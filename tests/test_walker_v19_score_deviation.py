"""The registered v19 pairing deviation: only the two named replays move."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import walker_v19_score as scorer  # noqa: E402
import walker_v19_score_deviation as deviation  # noqa: E402
from test_walker_v19_score import _records  # noqa: E402


def _with_registered_unmatched(**kwargs):
    records = _records(**kwargs)
    for seed, policy, episode_seed in deviation.DEVIATION:
        index = episode_seed - scorer.episode_seed_base(seed)
        arm = records[seed]["policies"][policy]["box"]["records"][index]["3cm"]
        arm["approach_matched"] = False
    return records


def test_refuses_anything_but_the_registered_pair():
    records = _records()
    with pytest.raises(ValueError):
        deviation.apply(records, "observed")
    records = _with_registered_unmatched()
    records[23]["policies"]["v19"]["box"]["records"][0]["3cm"]["approach_matched"] = (
        False
    )
    with pytest.raises(ValueError):
        deviation.apply(records, "observed")


def test_treatments_change_only_the_two_outcomes():
    records = _with_registered_unmatched()
    base = {t: deviation.apply(records, t) for t in deviation.TREATMENTS}
    assert deviation.unmatched(base["observed"]) == set()
    for t, treated in base.items():
        for seed, policy, episode_seed in deviation.DEVIATION:
            index = episode_seed - scorer.episode_seed_base(seed)
            arm = treated[seed]["policies"][policy]["box"]["records"][index]["3cm"]
            outcome = scorer.box_outcome(arm)
            if t == "succeed":
                assert outcome == "success"
            elif t == "fail":
                assert outcome != "success"
    # v18 index 195 failed and v19 index 4 succeeded in the fixture.
    _, v18 = scorer.success(base["observed"], 21, "v18")
    _, v19 = scorer.success(base["observed"], 22, "v19")
    assert v18[195] == 0 and v19[4] == 1
    assert (
        records[21]["policies"]["v18"]["box"]["records"][195]["3cm"].get("deviation")
        is None
    )


def test_stable_verdict_is_reported(tmp_path):
    scored = deviation.score_with_deviation(_with_registered_unmatched(), tmp_path)
    dev = scored["deviation"]
    assert dev["verdict_stable"]
    assert dev["result"] == {"primary": "holds", "adopt_v19": True}
    assert scored["primary"]["verdict"] == "holds"


def test_unstable_verdict_is_unresolved(tmp_path, monkeypatch):
    real = scorer.score

    def fake(records):
        scored = real(records)
        arm = records[21]["policies"]["v18"]["box"]["records"][195]["3cm"]
        if arm["deviation"] == "succeed":
            scored["adopt_v19"] = False
        return scored

    monkeypatch.setattr(scorer, "score", fake)
    scored = deviation.score_with_deviation(_with_registered_unmatched(), tmp_path)
    assert not scored["deviation"]["verdict_stable"]
    assert scored["deviation"]["result"] == "unresolved"
