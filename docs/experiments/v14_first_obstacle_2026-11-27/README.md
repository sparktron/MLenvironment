# v14 first-obstacle diagnostic

## Protocol

The hypothesis is that the 3 cm obstacle mainly blocks passage through
front-face foot contact. Count pairs where flat clears the marked location and
survives the next 60 steps, while 3 cm either fails to clear it or falls in
those 60 steps. The prediction is that a majority of these adverse pairs
end in a fall before crossing after a loaded front-face foot contact, with
the 95% paired-record bootstrap interval for that share entirely above 50%.
An interval entirely at or below 50% refutes the prediction. Otherwise the
result is inconclusive. Report 2 cm with the same analysis as a contrast.

Each v14 final checkpoint (seeds 21–25) runs 100 stochastic triplets. Each
triplet uses episode and policy RNG seed `140000 + 1000 * seed + index`
(zero-based index), and fresh worlds in all three arms. The obstacle arms
use the production terrain builder at the transfer suite's first center,
1.2 m, with the terrain shortened to one 20 cm long box. The flat arm marks
the same crossing location without a collider. All three arms use the
checkpoint's own frozen observation normalizer. Each obstacle arm must
match flat bitwise in per-control action, observation and torso x, z and
forward velocity before the first contact manifold. No-contact replays must
match for the full episode.

A foot passes when its entire world-axis bounding box goes beyond the far
edge. A crossing requires both foot boxes and the torso to be beyond the
far edge at the same control step. This geometric measure also counts
crossings that step on top of the box. Report first passage for each foot,
the 60-step survival after crossing, and falls over the full 800-step
episode. A time limit before 60 post-crossing steps censors that measure.
Report episode falls for the single-box course alongside the earlier
repeated-obstacle benchmark, which has a different exposure.

Contact manifolds are sampled every physics tick. A loaded contact has
positive normal force. A front-face foot contact has outward world-x normal
below −0.5, and is classified as toe contact if the point is in the front
quarter of the foot's local-x extent. Also report top, other foot, shin and
other contacts. Checkpoint collision settings are preserved. A link without a
collider cannot register contact in this run. Roll, pitch, forward speed
and foot bounds are retained around the crossing to inspect recovery.

Use 10,000 bootstrap draws with RNG seed 140, resampling complete triplets
within each checkpoint stratum. Episode-level intervals characterize these
five checkpoints. Report the counts by checkpoint to expose disagreement.
Timing and contact indicate candidate mechanisms for a follow-up intervention.

```bash
source .venv/bin/activate
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python scripts/walker_obstacle_diagnostic.py \
  --seed 21 --episodes 100 --out docs/experiments/v14_first_obstacle_2026-11-27/seed_21.json.gz
```

Repeat for seeds 22–25. Run one CPU process per checkpoint.

The smoke test exercised three seed-21 triplets. It verified single-box
geometry, exact approach matching, and that the v14 config leaves shin
colliders disabled. The full run independently replays those episode seeds.
Only the full run contributes to the reported counts.

## Results

All 500 triplets completed. `seed_21.json.gz` through `seed_25.json.gz`
contain the episode records and contact traces. `summary.json` contains the
pooled and per-seed counts and the bootstrap intervals. `run.txt` records
the pre-run commit and runtime. The ledger records the scored result and
the v15 follow-up protocol.
