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
