# Phase 3 stronger push and obstacle ladder

Protocol 2 uses training seeds 21–25 for v18, v23, and v24, with eight
episodes per checkpoint and condition on the same evaluation seeds 31001–31008.
Use the stock Phase 3 recovery, walking screen, normalization and episode
limit. The flat, 180 N push and 25 mm obstacle cases are direct repeats of
[protocol 1](../README.md).

| Case | Prespecified conditions |
|---|---|
| Stronger push | 450 N for 0.1 s on step 401. Seeded lateral direction, with flat and 180 N reference runs. |
| Obstacle ladder | Nominal heights of 15, 20, 25, 30 and 40 mm. All use 15% height jitter and 105 ± 20 cm spacing on the same seed panel. |

## Hypotheses before evaluation

1. The stronger push will produce at least five fewer earliest-window
   forward-speed recoveries out of 40 episodes in at least one family than
   the 180 N reference. Fewer than five in every family refutes this.
2. V24 will have greater mean forward distance than v23 across the five
   obstacle heights in at least four matched training seeds. Each height
   contributes equally. A tie counts as no improvement, and fewer than four
   wins refutes the hypothesis.

Report push exposure, survival, early and eventual forward-speed recovery,
and lateral-offset medians among complete windows. Compare lateral offsets
on the same complete evaluation episodes within each training seed. Report
walking-screen passes and forward distance for every obstacle height, along
with per-training-seed changes. The separate registered course evaluation
retains its own adoption decision.

Run an individual checkpoint with `scripts/phase3_robustness.py --protocol 2`.
The run plan records the exact commands and 15 checkpoint-normalizer pairs
before execution.

## Observed

All 15 checkpoints ran on clean commit `44d49f4` and matched the registered
model and normalizer hashes. The 360 checkpoint episodes in the three
reference cases reproduced protocol 1 exactly. The [run plan](run_plan.json),
[comparison data](comparison.json), and 15 compressed reports preserve the
commands, resolved evaluation configs, and all 960 checkpoint episodes.

### Obstacle ladder

Each cell gives walking-screen passes out of 40 and mean forward distance.

| Height | v18 | v23 | v24 |
|---|---:|---:|---:|
| 15 mm | 22/40 · 10.21 m | 31/40 · 12.60 m | 37/40 · 13.31 m |
| 20 mm | 15/40 · 8.16 m | 23/40 · 9.94 m | 20/40 · 9.36 m |
| 25 mm | 4/40 · 4.72 m | 6/40 · 6.76 m | 15/40 · 7.87 m |
| 30 mm | 0/40 · 3.46 m | 2/40 · 4.44 m | 4/40 · 5.13 m |
| 40 mm | 0/40 · 2.19 m | 0/40 · 2.38 m | 0/40 · 2.89 m |
| All heights | 41/200 · 5.75 m | 62/200 · 7.22 m | 76/200 · 7.71 m |

Across the five heights, v24 traveled farther than v23 in all five matched
training seeds. The median paired difference was +0.49 m, with a range of
+0.29 to +0.72 m. V23 also traveled farther than v18 in all five matched
seeds. V24 seeds 24 and 25 passed seven and six of eight runs at 15 mm,
respectively, and both failed all eight runs at 25 mm.

### Lateral push at 450 N

Each metric has 40 episodes per family. All 120 reached the push and were
eligible for the forward-speed test. At 180 N every episode recovered in the
first measurable window and survived the full episode.

| Metric | v18 | v23 | v24 |
|---|---:|---:|---:|
| Forward-speed recovery in first window | 38/40 | 39/40 | 36/40 |
| Forward-speed recovery by end of window | 40/40 | 40/40 | 40/40 |
| Survived the recovery window | 19/40 | 16/40 | 18/40 |
| Passed the walking screen | 13/40 | 9/40 | 10/40 |
| Median peak lateral offset among complete windows | 41.01 cm | 35.64 cm | 39.94 cm |

V24 and v23 shared 12 complete lateral windows across three training seeds
at 450 N. V24 had a higher median offset in each of those three seeds.
The other two seeds had zero shared complete windows. Pooled offset medians
therefore describe the survivors of each family.

## Interpretation

The obstacle hypothesis was supported on this panel. V24 led on aggregate
passes and distance across the ladder, and v23 led at 20 mm. The lower rungs
resolved differences among the checkpoints that failed the original 25 mm
case. The 40 mm rung was a floor for walking-screen passes.

The forward-speed hypothesis was refuted. The earliest-window count dropped
by two, one, and four for v18, v23, and v24, respectively. Every episode met
the forward-speed criterion, but 67 of the 120 episodes fell before the end
of the recovery window. This makes survival through the window a more useful
primary measure for this stronger push. Differences in survival were small
and varied by training seed.

For future comparisons, use the 15–30 mm rungs to track obstacle progress,
retain 40 mm as a stress case, and score the 450 N push on survival and
complete-window lateral offset alongside forward speed. The five trained
seeds provide the paired comparison units. The episodes within each seed
are repeated evaluations of the same checkpoint.
