# v14 flat reward decomposition (2026-11-27)

Telemetry only. Splits v14's lower flat return (vs v9, seeds 21–25) into reward
terms. The script, `scripts/walker_flat_reward_decomposition.py`, was committed
with its reading rule (`afc615e`) before the full run, after a two-episode
smoke test on seed 21. It replays the registered v14 evaluation's flat condition
exactly; all ten policy-seed mean returns reproduce
`../v14_push_2026-11-27/seed_<s>.json.gz` to 1e-6.

- `seed_<s>.json`: per-seed deltas with bootstrap intervals for every reward
  term and every episode-summary metric, plus the reproduction check.
- `seed_<s>.raw.json.gz`: per-episode component totals and summaries.
- `summary.json`: per-seed results plus the pooled reading.

Reproduce (from the repository root, after `source .venv/bin/activate`):

```bash
for s in 21 22 23 24 25; do
  OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python scripts/walker_flat_reward_decomposition.py \
    --seeds $s --out docs/experiments/v14_flat_reward_2026-11-27/seed_$s.json &
done; wait
```

```bash
D=docs/experiments/v14_flat_reward_2026-11-27
python scripts/walker_flat_reward_decomposition.py --out $D/summary.json \
  --combine $D/seed_21.json,$D/seed_22.json,$D/seed_23.json,$D/seed_24.json,$D/seed_25.json
```

The ledger entry of 2026-11-27 ("Where v14's flat return went") has the result.
