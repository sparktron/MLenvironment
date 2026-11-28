# Ramp-end rescore of the ramped configs (2026-11-27)

Before the 2026-11-27 fix, the evaluation env scored configs trained with
`training.velocity_target_ramp` at the ramp's *start* target (0.15 m/s), not its
end (1.0 m/s). This directory re-scores every stored return that can be
re-scored at 1 m/s. Interpretation is in `docs/walker_learning_history.md`
("Ramp-End Rescore").

## Which configs can be re-scored

Of the ramped configs, only v9 (`walker_reward_v9_flight_cost`, seeds 21–25)
still has checkpoints. v2–v8, the v7 corrected rerun and v8 exist only as ledger
text; their checkpoints were in the disposable `outputs/` directory and are
gone. `walker_reward_v10_stance_duty` and `walker_low_velocity_candidate` are
retrained from scratch for seeds 21–25 (`retrain.sh`). Those runs are new
policies, not re-scores of the originals.

## v9 re-score (done)

The target is not in the observation, so a re-run must reproduce every episode
exactly except for its return. Two studies were re-run through the fixed path:

- The registered v14 evaluation's v9 arm (`scripts/walker_v14_evaluation.py
  --policies v9`, 100 stochastic episodes per condition and seed, the same episode
  seeds as `docs/experiments/v14_push_2026-11-27/`).
- The 2026-11-18 forced-lift study (`scripts/walker_forced_lift.py`, 40 paired
  episodes per dose). Its pre-fix summaries are copied into
  `forced_lift_2026-11-18/` from the gitignored `outputs/_reports/forced_lift/`.

```bash
source .venv/bin/activate
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH=scripts
for s in 21 22 23 24 25; do
  python scripts/walker_v14_evaluation.py --seed $s --episodes 100 --policies v9 \
    --out docs/experiments/ramp_end_rescore_2026-11-27/v14eval_v9_seed_$s.json
  python scripts/walker_forced_lift.py --seed $s \
    --out docs/experiments/ramp_end_rescore_2026-11-27/forced_lift_seed_$s.json
done   # the run used one process per job, in parallel; outputs were then gzipped
python scripts/walker_ramp_end_rescore.py \
  --out docs/experiments/ramp_end_rescore_2026-11-27/summary.json
```

Launch time and commit are in `run.txt`.

**Check.** For all 4,000 transfer episodes (row by row), the episode seed,
length, fall flag, displacement and push schedule match the pre-fix records
exactly. So do the swings, clearance, falls and mean length of the five
dose-0.4 summaries and the 35 forced-lift cells (`invariant mismatches: 0`).

## Files

| File | Contents |
|---|---|
| `v14eval_v9_seed_<s>.json.gz` | v9 rows for every registered condition at 1 m/s |
| `forced_lift_seed_<s>.json` | Forced-lift summaries per dose at 1 m/s |
| `forced_lift_2026-11-18/seed_<s>.json` | Pre-fix forced-lift summaries (0.15 m/s) |
| `summary.json` | Pre/post v9 returns, v14 − v9 with paired 95% bootstrap intervals, forced-lift verdicts |
| `retrain.sh`, `run.txt` | v10 / low-velocity retrain and evaluation chain, with timestamps |
