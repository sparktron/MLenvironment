# v16 cadence-shaping continuation (2026-11-29/30)

Pre-registration and result: the `docs/walker_learning_history.md` entries
dated 2026-11-29 (pre-registration) and 2026-11-30 (result).

**Verdict:** gate passes (5/5), primary inconclusive (3/5 wins), retention
passes. v14 is retained.

## Files

| File | Contents |
|---|---|
| `training_launch.txt` | Launch command, frozen v14 hashes, backup location, completion line |
| `aggregate.csv`, `metrics_summary.csv` | `multi-seed` training summaries (built-in 20-episode eval; not the registered measure) |
| `eval_run.txt` | Evaluation commit, start and finish times, exit code |
| `eval_seed_<s>.json.gz` | `scripts/walker_v14_evaluation.py --policies v14,v16` (transfer conditions, forced-lift probe) |
| `gait_seed_<s>.json.gz` | `scripts/walker_gait_speed.py --policies v14,v16` (per-episode steps for cadence and step length) |
| `*_seed_<s>.log` | Progress logs for the two evaluators |
| `scores.json` | Output of `scripts/walker_v16_score.py` (gate, primary, retention, reported items, per seed) |

## Reproduce the score

```bash
PYTHONPATH=scripts python scripts/walker_v16_score.py --dir docs/experiments/v16_cadence_2026-11-29 --out docs/experiments/v16_cadence_2026-11-29/scores.json
```

The scorer refuses to run unless frozen v14 reproduces its registered
2026-11-27 fall counts.
