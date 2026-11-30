# v16 attribution control: unchanged-v14 continuation (2026-11-30)

Pre-registration and result: the `docs/walker_learning_history.md` entries
"2026-11-30 — v16 Attribution Control" (pre-registration, then result).

**Verdict:** gate passes (5/5); **cadence credited**. On push_180,
v16 − control = −16.6 points [−21.0, −12.6], with v16 lower in 5/5 seeds.
Extra training alone (control − v14) is −3.0 [−8.2, +2.0]. v14 stays
adopted until a registered adoption test of v16.

## Files

| File | Contents |
|---|---|
| `training_launch.txt` | Launch command, frozen v14 hashes, backups, start and completion lines, control checkpoint hashes |
| `aggregate.csv`, `metrics_summary.csv` | `multi-seed` training summaries (built-in 20-episode eval; not the registered measure) |
| `eval_run.txt` | Evaluation commit, start and finish times, exit code |
| `eval_seed_<s>.json.gz` | `scripts/walker_v14_evaluation.py --policies v14,v16,v14ctl` |
| `gait_seed_<s>.json.gz` | `scripts/walker_gait_speed.py --policies v14,v16,v14ctl` |
| `*_seed_<s>.log` | Progress logs for the two evaluators |
| `scores.json` | Output of `scripts/walker_v16_control_score.py` |

## Reproduce the score

```bash
PYTHONPATH=scripts python scripts/walker_v16_control_score.py --dir docs/experiments/v16_control_2026-11-30 --out docs/experiments/v16_control_2026-11-30/scores.json
```

The scorer refuses to run unless frozen v14 and v16 reproduce their
registered fall counts and v16 its registered checkpoints.
