# v14 push-recovery continuation

The [walker decision ledger](../../walker_learning_history.md) contains the
November 20 pre-registration and decision rules. The primary prediction is
that v14 improves 180 N episode fall rates in at least four of five matched
seeds, using non-overlapping Wilson intervals. The refutation threshold is
improvement in at most one seed. Transfer and retention have separate criteria.

[Training provenance](training_launch.txt) records the exact command, commit,
checkpoint and normalizer hashes, and package versions. The five runs used the
registered 24 environments per seed and ran sequentially. The reported CPU
count in the launcher pertains to its process context. All five runs saved
final checkpoints and the launcher exited successfully. The CSV files contain
the training runner's summaries. The model and normalizer files are local in
`outputs/walker_reward_v14_push_continuation/`.

Before the full evaluation, the seed-21 pair ran a three-episode smoke test in
every condition to verify the pipeline and the two push schedules. Those
episodes are excluded from the result files. Each full condition uses 100
stochastic episodes per policy and seed. The single-worker evaluation uses the
transfer suite's episode-seed set, `seed` through `seed + 99`, for each policy.
The action RNG is reset by seed for each policy and condition. State divergence
and episode length can change which later actions draw the same random values.
Forced lift runs on flat for both policies and uses the existing eight-step
pulse at doses 0 and 0.4. Per-push survival counts require the specified number
of recorded steps after the push, so time limits can censor late pulses.

From the repository root, run the following for each seed 21–25.

```bash
source .venv/bin/activate
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python scripts/walker_v14_evaluation.py \
  --seed 21 --episodes 100 --out docs/experiments/v14_push_2026-11-27/seed_21.json
```

## Results (2026-11-27)

The five `seed_<s>.json.gz` files are the gzipped outputs of the command above,
one per seed, run in parallel on single workers. `scores.json` is the output of
the scorer committed before the results existed:

```bash
python scripts/walker_v14_score.py --dir docs/experiments/v14_push_2026-11-27 \
  --out docs/experiments/v14_push_2026-11-27/scores.json
```

H-push, H-general and H-cost hold (5/5 seeds each); H-balance is refuted (0/5,
with seed 25 significantly worse). Under the registered rule v14 is adopted as
the new base. The ledger entry of 2026-11-27 has the table and interpretation.
