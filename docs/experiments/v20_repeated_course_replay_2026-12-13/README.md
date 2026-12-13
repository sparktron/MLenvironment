# v18 and v20 repeated 3 cm course replay

## Protocol

Replay just the repeated 3 cm condition from the v20 evaluation. Use the
same 200 stochastic episodes per policy and seed for seeds 21–25, on the
registered block `8_000_000 + 1000 * seed + index`. Terrain, physics,
observation normalization and policy sampling match the registered
evaluation. Check the model and normalizer hashes and require exact
equality of every original episode row. Require matching box bounds for
each paired episode. This is telemetry on existing episodes.

The descriptive prediction is that v20's increase in clearance conditional
on reaching a box is larger at box 1 than over encounters with boxes 2–4.
If the first-box difference is no larger, this prediction fails. The
comparison after box 1 conditions on which episodes survived far enough
to reach the box. Report all ordinals, the at-risk counts and per-seed
results. The diagnostic has no adoption rule.

Record the first control step when a foot reaches each box's near x edge
or loads the box. Record the first control step when both foot bounding
boxes and torso are beyond its far x edge. Separately record whether a foot
ever overlapped the box horizontally or made contact, so progress around
the edge is visible. Contacts are sampled after each physics tick using the
existing foot, toe, shin and body classifications. Save the first loaded
step of each contact type. Geometry retains v18 and v20's collision
settings.

Assign a fall to the furthest box reached if that box was still uncleared.
If it had cleared, assign the fall to the interval after that box. Record
the lag and distinguish falls within 60 steps. Report the recorded contact
types in before-crossing falls, as well as terminal x/y and fall reason.
An out-of-time episode is a separate outcome. A fall assigned to a box
does not establish that its contact caused the fall.

```bash
source .venv/bin/activate
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH=scripts python scripts/walker_course_replay.py \
  --seed 21 --out docs/experiments/v20_repeated_course_replay_2026-12-13/seed_21.json.gz
```

Repeat for seeds 22–25. The local v20 evaluation files are the source
records. Replay artifacts record their hashes.
