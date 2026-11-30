# v16 adoption test on fresh episode seeds (2026-11-30)

Pre-registration and result: the `docs/walker_learning_history.md` entries
"2026-11-30 — v16 Adoption Test on Fresh Episode Seeds" (pre-registration,
then result).

**Verdict:** **not adopted; v14 retained.**
- The primary holds: on push_180, v16 − v14 = −21.4 points
  [−24.6, −18.4], with v16 lower in 5/5 seeds.
- Flat retention passes.
- Uneven retention fails: seed 25 falls 91 → 192 of 200.
- Forced-lift retention fails: pooled +15.6 [+12.2, +18.9], with seeds 21 and
  25 clearly regressed.

## Files

| File | Contents |
|---|---|
| `eval_run.txt` | Evaluation commit, start and finish times, exit code |
| `eval_seed_<s>.json.gz` | `scripts/walker_v14_evaluation.py --policies v14,v16 --episodes 200 --episode-seed-base <2000000+1000*s>` |
| `gait_seed_<s>.json.gz` | `scripts/walker_gait_speed.py`, same arguments |
| `*_seed_<s>.log` | Progress logs for the two evaluators |
| `scores.json` | Output of `scripts/walker_v16_adoption_score.py` |

## Reproduce the score

```bash
PYTHONPATH=scripts python scripts/walker_v16_adoption_score.py --dir docs/experiments/v16_adoption_2026-11-30 --out docs/experiments/v16_adoption_2026-11-30/scores.json
```

The scorer refuses to run unless the episode seeds, episode counts and
checkpoints match the registration and the two recorders agree.
