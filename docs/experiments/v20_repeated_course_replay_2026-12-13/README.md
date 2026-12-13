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

## Observed

All 1,000 pairs matched layout bounds, and all 2,000 episode rows exactly
reproduced the source evaluation. The run used commit `1d63e6e`.
`run.txt` records the runtime. The compressed seed files contain the
episodes, first loaded contacts by type, crossing steps, box bounds and
terminal states. `summary.json` contains counts for every box and seed.

| Box | v18 cleared / reached | v20 cleared / reached | Fell before clearing, v18 → v20 | Fell after clearing, before reaching next box, v18 → v20 |
|---|---:|---:|---:|---:|
| 1 | 637/993 (64.1%) | 794/990 (80.2%) | 356 → 194 | 69 → 49 |
| 2 | 349/568 (61.4%) | 547/747 (73.2%) | 219 → 200 | 27 → 44 |
| 3 | 195/322 (60.6%) | 385/503 (76.5%) | 127 → 117 | 15 → 15 |
| 4 | 128/180 (71.1%) | 284/371 (76.5%) | 52 → 86 | 16 → 13 |

| Seed | Mean boxes cleared, v18 → v20 | Most frequent pre-clearance fall, v18 → v20 |
|---|---:|---:|
| 21 | 0.68 → 2.94 | Box 1 (101) → Box 2 (37) |
| 22 | 3.56 → 5.34 | Box 3 (32) → Box 3 (17) |
| 23 | 2.25 → 2.13 | Box 2 (45) → Box 2 (48) |
| 24 | 0.44 → 1.92 | Box 1 (133) → Box 2 (50) |
| 25 | 0.96 → 1.26 | Box 1 (74) → Box 1 (66) |

Overall course falls were 974/1,000 for v18 and 943/1,000 for v20.
Before reaching box 1, 7 and 10 episodes fell. After reaching an uncleared
box, 823 and 778 fell, including 538 and 601 with a loaded front-face
foot contact. Between boxes, 144 and 155 fell, including 134 and 148 within
60 steps of clearing. Those counts use the last reached box to assign a
location. Across all episodes the mean number cleared was 1.58 and 2.72.
Only 5 of 1,577 v18 clearances and 24 of 2,720 v20 clearances had no sampled
horizontal overlap or contact.

## Interpretation

The descriptive prediction holds. The conditional clearance gain was
16.1 percentage points at box 1 and 12.2 points pooled across encounters
with boxes 2–4 (62.8% → 75.0%). v20 makes progress beyond the first box
while encountering later boxes more often. Its highest pre-clearance fall
count is now at box 2. The most common remaining failure is reaching a
box and falling before crossing, frequently after front-face contact.
Extra exposure and different survivor populations affect later counts.
The replay cannot determine which contact caused a fall or isolate
recovery from the preceding box as the cause of a later failure.

The next course test should measure later-box entry as well as full-course
survival. v18 remains adopted under the v20 retention and repeated-course
rules.
