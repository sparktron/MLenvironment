# Phase 4 checkpoint promotion gates

Gate version 1 scores the [Phase 3 protocol 2 panel](../phase3_robustness/followup/README.md).
A family must pass both gates. V23 is the incumbent selected by the
[registered course evaluation](../v24_weak_teacher_continuation/scores.json).

| Gate | Required checks |
|---|---|
| Obstacles | Strictly higher mean forward distance than the incumbent in at least four of five matched training seeds, weighting each of the five obstacle heights equally. At least as many walking-screen passes as the incumbent across the full ladder. |
| 450 N lateral push | Survive the 60-step post-force window in at least four of eight episodes in **every** training seed. Match or exceed the incumbent's survival count in **each** matched training seed. |

The obstacle distance rule carries forward the Phase 3 ladder hypothesis.
Pooled pass retention allows a trade across heights, so the report also gives
pass counts by height. The per-seed push floor requires survival in at least
half the trials of each checkpoint. Missed pushes, censored windows, and
falls before the end of the window contribute zero survivors. Forward-speed
recovery is diagnostic because it returned early in episodes that later fell.

Use five matched training seeds and the same eight evaluation seeds for every
family. This first application is retrospective because the Phase 3 results
were already available when the gates were defined. Use a fresh held-out
evaluation seed panel with the same conditions and frozen thresholds for a
future promotion decision.

```bash
source .venv/bin/activate
python scripts/phase4_promotion.py \
  --reports docs/experiments/phase3_robustness/followup \
  --incumbent v23 \
  --output outputs/phase4_promotion/gate_report.json
```

The scorer checks the evaluation panel, protocol conditions, and checkpoint
and normalizer provenance before scoring. It records the source plan and
report hashes alongside the per-training-seed decisions.

## Decisions on fresh panels

- [v25, 2026-12-29](v25_2026-12-29/README.md): fails both gates. V23 stays.

## Retrospective application

The [machine-readable gate report](gate_report.json) covers all 15 archived
checkpoints. V24 passes the obstacle gate. No family meets the 450 N
requirements, so the panel yields no promotion and v23 remains the incumbent.

| Family | Distance wins vs v23 | Ladder passes | Obstacle gate | Push survivors | Push gate |
|---|---:|---:|---|---:|---|
| v18 | 0/5 | 41/200 | Fail | 19/40 | Fail |
| v23 | Reference | 62/200 | Reference | 16/40 | Fail |
| v24 | 5/5 | 76/200 | Pass | 18/40 | Fail |

V23 provides the zero-delta reference for the obstacle improvement check.
V24 retained more total ladder passes even though it lost three passes to
v23 at the 20 mm rung.

| Training seed | Obstacle mean distance v18 / v23 / v24 | 450 N survivors v18 / v23 / v24 |
|---|---:|---:|
| 21 | 5.13 / 8.20 / 8.65 m | 2/8 · 1/8 · 3/8 |
| 22 | 8.28 / 9.20 / 9.92 m | 4/8 · 2/8 · 3/8 |
| 23 | 7.16 / 8.11 / 8.40 m | 1/8 · 0/8 · 0/8 |
| 24 | 3.84 / 5.25 / 5.75 m | 5/8 · 6/8 · 6/8 |
| 25 | 4.33 / 5.35 / 5.83 m | 7/8 · 7/8 · 6/8 |

V18 misses the push floor in seeds 21 and 23 and loses one survivor relative
to the incumbent in seed 24. V23 and v24 both miss the floor in seeds 21–23.
V24 also loses one survivor relative to v23 in seed 25. This illustrates why
the gate checks survival per seed even when pooled survival increases.
