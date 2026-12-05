# v18 swing-perturbation continuation (2026-12-04)

Pre-registration and result: the `docs/walker_learning_history.md` entries
"2026-12-02 — v18 Swing-Perturbation Continuation From v17" (pre-registration)
and "2026-12-05 — v18 … Result".

**Verdict:** **adopted; v18 replaces v14 as the adopted walker.**
- Gate passes: v18 steps at 6.34–6.44 Hz in 5/5 seeds.
- The primary holds: on push_180, v18 − v14 = −22.3 points [−25.4, −19.2],
  with v18 lower in 5/5 seeds.
- Retention against v14 passes on all three checks:
  - flat: 5/5 seeds on falls and on displacement;
  - uneven: −40.0 [−43.3, −36.7], no seed clearly regressed;
  - forced lift (dose 0.4): −18.5 [−21.7, −15.3], no seed clearly
    regressed. Forced lift is in-distribution for v18.
- Secondaries against v17 all hold: push −1.7 [−4.0, +0.7], uneven +0.6
  [−1.7, +2.8], forced lift −38.8 [−42.1, −35.4].

## Files

| File | Contents |
|---|---|
| `training_launch.txt` | Training launch and completion record, checkpoint hashes |
| `eval_run.txt` | Evaluation commit, start and finish times, exit code |
| `eval_seed_<s>.json.gz` | `scripts/walker_v14_evaluation.py --policies v14,v17,v18 --episodes 200 --episode-seed-base <4000000+1000*s>` |
| `gait_seed_<s>.json.gz` | `scripts/walker_gait_speed.py`, same arguments |
| `*_seed_<s>.log` | Progress logs for the two evaluators |
| `scores.json` | Output of `scripts/walker_v18_score.py` |

## Reproduce the score

```bash
PYTHONPATH=scripts python scripts/walker_v18_score.py --dir docs/experiments/v18_swing_perturbation_2026-12-04 --out docs/experiments/v18_swing_perturbation_2026-12-04/scores.json
```

The scorer refuses to run unless the episode seeds, episode counts and the v14
and v17 checkpoints match the registration and the two recorders agree.
