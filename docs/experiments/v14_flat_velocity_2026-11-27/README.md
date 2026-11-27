# v14 vs v9 flat velocity split (2026-11-27)

Per-step forward speed for the registered flat condition: v9 vs v14, seeds 21–25,
100 stochastic episodes per policy and seed. Interpretation is in
`docs/walker_learning_history.md` ("v14's Flat Velocity Loss Split: Overspeed vs
Backward").

## Reproduce

```
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python scripts/walker_flat_reward_decomposition.py \
  --seeds 21 --out docs/experiments/v14_flat_velocity_2026-11-27/seed_21.json \
  --velocity-npz docs/experiments/v14_flat_velocity_2026-11-27/seed_21.velocity.npz
# ... seeds 22-25, then:
python scripts/walker_flat_reward_decomposition.py \
  --combine seed_21.json,...,seed_25.json --out summary.json
```

Script at `ca90453`; reading rule in its docstring, committed before the run.
Later the same day the evaluation env was fixed to score ramped configs at the ramp
end. Running the current script scores v9 at 1.0 m/s, so `term_as_evaluated`
and the return reproduce these files' `return_at_ref` rather than the registered
v9 returns. Check out `ca90453` to reproduce the files byte for byte.
Checkpoints are `outputs/<config>/seed_<s>/checkpoints/final_model.zip` (gitignored).

## Files

| File | Contents |
|---|---|
| `seed_<s>.json` | Per-seed v14 − v9 bootstrap deltas: return, components, gait summary, and the `velocity` block |
| `seed_<s>.raw.json.gz` | Per-episode records, including per-episode velocity stats |
| `seed_<s>.velocity.npz` | Per-step `lin_vel_x` (float32), key `s<seed>_<policy>_ep<i>` |
| `summary.json` | All seeds plus the pooled reading |

## Velocity block keys (per episode, then averaged)

- `term_as_evaluated`: velocity reward total at the env's configured target
  (v9 0.15 m/s, v14 1.0 m/s).
- `return_at_ref`: return with the velocity term rescored at 1 m/s.
- `sum_v`, `sum_clip`: Σv and Σclip(v, 0, 1).
- `over` = Σmax(v − 1, 0); `back` = Σmax(−v, 0); `clip_loss` = over − back = Σv − Σclip.
- `steps_over`, `steps_back`, `mean_v`, `std_v`.
- `residual` = forward displacement / control dt − Σv (60 Hz sampling vs integrated path).

## Checks

- Each step's velocity term equals clip(v, 0, t) / t at the configured t to 1e-9.
- Each step's component sum equals its reward to 1e-5.
- All ten mean returns reproduce the registered evaluation
  (`docs/experiments/v14_push_2026-11-27/`) exactly.
