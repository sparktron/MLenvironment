# Phase 3 robustness benchmark

Protocol 1 evaluates one walker checkpoint on eight fixed evaluation seeds
(`31001`–`31008`), for up to 800 steps per episode. The reproducible case
definitions are in [the benchmark script](../../../scripts/phase3_robustness.py).
The benchmark uses the regular walker diagnostics environment, including the
evaluation reward configuration and the checkpoint's frozen normalizer.

| Case | Condition |
|---|---|
| Flat | Same-seed reference for lateral movement |
| Uneven | 3.5 cm heightfield with an 80 cm wavelength |
| Obstacles | 2.5 cm nominal blocks with 15% height jitter and 105 ± 20 cm spacing |
| Push | One seeded lateral push of 180 N for 0.1 s, starting on step 401 |

The walking screen requires an episode without a fall, at least 3 m of
forward travel, peak torso height below 1 m, and at least two alternating
touchdowns. The flat run also exercises zero actions and synchronized sagittal
joint pulses. Separate arena controls exercise an idle timeout and a scripted
knockout. These controls check that the benchmark distinguishes the intended
behaviors on the actual environments.

Forward-speed recovery requires at least 0.2 m/s over the 20 steps before the
push. Recovery time starts after the force ends and stops when a trailing
10-step mean reaches 80% of the pre-push speed, within 60 steps. The report
counts exposed, eligible, recovered, surviving, and censored episodes
separately. Peak lateral offset is the largest absolute difference in torso
lateral travel between the push and flat rollouts of the same seed, measured
from the last step before the push. Only complete pairs contribute to the
median offset.

## Run a checkpoint

```bash
source .venv/bin/activate
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python scripts/phase3_robustness.py \
  --checkpoint outputs/walker_reward_v18_swing_perturbation_continuation/seed_21/checkpoints/final_model.zip \
  --output outputs/phase3_robustness/v18_seed21.json
```

Pass `--config-name` for checkpoints trained with another preset. Compare
runs with matching evaluation physics and control timing. The JSON records
per-episode outcomes and both checkpoint and normalizer hashes.

## Initial baseline

The [v18 seed 21 result](v18_seed21.json) establishes one checkpoint baseline.
The evaluation seeds vary terrain and initial conditions for that checkpoint.
A comparison of learned policies needs multiple independently trained
checkpoint seeds.

| Case | Walking screen passes | Falls | Mean forward distance |
|---|---:|---:|---:|
| Flat | 8/8 | 0/8 | 14.81 m |
| Uneven | 6/8 | 2/8 | 11.46 m |
| Obstacles | 0/8 | 8/8 | 2.55 m |
| Push | 8/8 | 0/8 | 14.80 m |

All eight push episodes met the forward-speed criterion in the first possible
10 steps (0.167 s). The speed measure therefore had no resolution across this
checkpoint's episodes at 180 N. The paired peak lateral offset had a median
of 9.7 cm and ranged from 5.0 to 23.8 cm. Both scripted walkers failed all
eight flat screen attempts. In the arena, the idle agents timed out without
hits and the scripted attacker won with four hits.

## Five-seed comparison

The [v18, v23, and v24 comparison](five_seed/README.md) repeats protocol 1
for all five training seeds of each checkpoint family. It includes the
run plan, paired comparison, and all 15 per-episode reports.

## Difficulty follow-up

[Protocol 2](followup/README.md) adds a 450 N push and five obstacle heights
from 15 to 40 mm, including the original 25 mm reference. Select it with
`--protocol 2`; the default remains protocol 1.
