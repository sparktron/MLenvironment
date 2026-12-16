"""The v23 launcher changes only the teacher's update count."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import walker_train_obstacle_teacher as teacher  # noqa: E402
import walker_train_v22 as v22  # noqa: E402
import walker_train_v23 as v23  # noqa: E402


def test_v23_reuses_v22_config_under_a_new_experiment_name():
    assert v23.EXPERIMENT == f"{v22.CONFIG}_weak_teacher"
    assert v23.EXPERIMENT not in (f"{v22.CONFIG}_control", f"{v22.CONFIG}_teacher")
    assert v23.UPDATES_PER_ROLLOUT == 1


def test_push_teacher_defaults_to_four_updates():
    callback = teacher.PushTeacher(Path("unused.zip"), [8, 8, 8], use_teacher=True)
    assert callback.updates_per_rollout == teacher.TEACHER_UPDATES_PER_ROLLOUT == 4
    weak = teacher.PushTeacher(
        Path("unused.zip"), [8, 8, 8], use_teacher=True, updates_per_rollout=1
    )
    assert weak.updates_per_rollout == 1


def test_push_teacher_rejects_zero_updates():
    with pytest.raises(ValueError):
        teacher.PushTeacher(
            Path("unused.zip"), [8, 8, 8], use_teacher=True, updates_per_rollout=0
        )
