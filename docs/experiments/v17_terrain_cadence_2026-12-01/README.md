# v17 terrain-robust cadence continuation (2026-12-01)

Pre-registration and result: the `docs/walker_learning_history.md` entries
"2026-12-01 — v17 Terrain-Robust Cadence Continuation From v16"
(pre-registration, then result).

**Verdict:** **not adopted; v14 retained.**
- Gate passes: v17 steps at 6.37–6.43 Hz in 5/5 seeds.
- The primary holds: on push_180, v17 − v14 = −23.0 points [−26.3, −19.7],
  with v17 lower in 5/5 seeds.
- Flat and uneven retention pass. Uneven is −40.3 points [−43.7, −37.0]
  against v14; seed 25 recovers from 190 to 9 falls of 200.
- Forced-lift retention fails: pooled +20.1 [+16.4, +23.8], with seeds 21, 22
  and 25 clearly regressed.
- Secondary: the push gain is kept (v17 − v16 = +1.7 [−0.4, +3.8]).

## Files

| File | Contents |
|---|---|
| `training_launch.txt` | Training launch and completion record, checkpoint hashes |
| `eval_run.txt` | Evaluation commit, start and finish times, exit code |
| `eval_seed_<s>.json.gz` | `scripts/walker_v14_evaluation.py --policies v14,v16,v17 --episodes 200 --episode-seed-base <3000000+1000*s>` |
| `gait_seed_<s>.json.gz` | `scripts/walker_gait_speed.py`, same arguments |
| `*_seed_<s>.log` | Progress logs for the two evaluators |
| `scores.json` | Output of `scripts/walker_v17_score.py` |

## Reproduce the score

```bash
PYTHONPATH=scripts python scripts/walker_v17_score.py --dir docs/experiments/v17_terrain_cadence_2026-12-01 --out docs/experiments/v17_terrain_cadence_2026-12-01/scores.json
```

The scorer refuses to run unless the episode seeds, episode counts and the v14
and v16 checkpoints match the registration and the two recorders agree.
