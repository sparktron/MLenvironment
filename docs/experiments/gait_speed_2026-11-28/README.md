# Gait speed and cadence on flat and 180 N pushes (2026-11-28)

Tests the pre-registered slower-gait explanation (H-slow) for the
from-scratch low-velocity baseline's better 180 N push survival. The
pre-registration and result are both in `docs/walker_learning_history.md`
(2026-11-28). **Verdict: refuted.** Low-vel is only 3–10% slower. Matching on
pre-push velocity does not remove its push-survival advantage over v10 or v9.
The large difference is cadence: about 6.5 steps/s against about 4.

## Files

- `gait_speed_seed_<s>.json.gz` — the raw record for each seed, gzipped with
  `mtime=0`. It holds the four policies (lowvel, v9, v10, v14) and the two
  conditions (flat, push_180), with 100 stochastic episodes each. Each episode
  stores:
  - the per-step `lin_vel_x`;
  - the 0-based step indices of debounced touchdowns (either foot);
  - the push steps;
  - the fall flag.
- `summary.json` — the output of `--analyse`: per-seed gait summaries and the
  P1/P2/P3 statistics with the verdict.
- `gait_speed_seed_<s>.log` and `run.txt` — the commit, command and timestamps.

## Reproduce

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH=scripts \
  python scripts/walker_gait_speed.py --seed 21 --episodes 100 \
  --out docs/experiments/gait_speed_2026-11-28/gait_speed_seed_21.json.gz
```

```bash
PYTHONPATH=scripts python scripts/walker_gait_speed.py \
  --analyse docs/experiments/gait_speed_2026-11-28 \
  --summary-out docs/experiments/gait_speed_2026-11-28/summary.json
```

The runs need the seed 21–25 `final_model.zip` checkpoints in `outputs/` for
the four configs. Episode seeds are `seed..seed+99`, the same as
`docs/experiments/v14_push_2026-11-27/`, and fall counts reproduce that
evaluation exactly.

## Follow-up: cadence test (H-cadence)

`cadence_summary.json` holds the output of the pre-registered H-cadence test
(ledger, 2026-11-28). It compares within-policy episode cadence with
per-push survival on push_180, and was produced from the same records with no
new rollouts:

```bash
PYTHONPATH=scripts python scripts/walker_gait_speed.py \
  --analyse docs/experiments/gait_speed_2026-11-28 --cadence \
  --summary-out docs/experiments/gait_speed_2026-11-28/cadence_summary.json
```

**Verdict: inconclusive.** Pooled r is 0.07 (95% CI 0.02 to 0.13) for low-vel,
0.05 for v9 and 0.03 for v10. The v9 and v10 intervals include 0.
