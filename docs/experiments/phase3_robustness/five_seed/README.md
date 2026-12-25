# Phase 3 five-seed checkpoint comparison

This run reused [protocol 1](../README.md) for v18, v23, and v24 on training
seeds 21–25 and evaluation seeds 31001–31008. The evaluation environments
matched after config resolution and before applying the same four terrain
cases. All 15 model and normalizer hashes matched the registered manifest.
The v18 seed 21 report reproduced the original pilot exactly.

The [run plan](run_plan.json) was recorded before execution on clean commit
`608891b`. It records the configuration, commands, hashes, and the hypothesis
that v24 would reduce median peak lateral offset relative to v23 in at least
four matched training seeds, with at least as many push-window survivors in
every training seed. The [machine-readable comparison](comparison.json) and
15 compressed reports in this directory retain the outcome for every episode.
The [separately registered v24 course evaluation](../../v24_weak_teacher_continuation/scores.json)
retained v23 as the training base.

## Observed

Each cell gives walking-screen passes out of 40 and mean forward distance.
There are five training seeds per family and eight episodes per terrain for
each checkpoint.

| Terrain | v18 | v23 | v24 |
|---|---:|---:|---:|
| Flat | 40/40 · 14.55 m | 40/40 · 15.02 m | 40/40 · 15.07 m |
| Uneven | 31/40 · 11.63 m | 37/40 · 13.04 m | 38/40 · 12.89 m |
| Obstacles | 4/40 · 4.72 m | 6/40 · 6.76 m | 15/40 · 7.87 m |
| Lateral push | 40/40 · 14.52 m | 40/40 · 15.02 m | 40/40 · 15.03 m |

Mean obstacle episode length was 321 steps for v18, 434 for v23, and 499 for
v24. V24 gained 12 obstacle passes and lost three on the same training-seed
and evaluation-seed pairs compared with v23.

All 120 push episodes reached the 180 N impulse, survived the recovery window,
and cleared the forward-speed threshold at the earliest measurable point,
0.167 s after the force ended. All lateral windows were complete. Pooled median
peak offset was 7.76 cm for v18, 8.33 cm for v23, and 8.48 cm for v24.

| Training seed | Obstacle passes v18 / v23 / v24 | v24 − v23 obstacle distance | v24 − v23 median peak lateral offset |
|---|---:|---:|---:|
| 21 | 0 / 3 / 4 | +1.31 m | −2.86 cm |
| 22 | 3 / 2 / 7 | +1.66 m | −7.57 cm |
| 23 | 1 / 1 / 4 | +2.22 m | −0.15 cm |
| 24 | 0 / 0 / 0 | +0.05 m | +2.16 cm |
| 25 | 0 / 0 / 0 | +0.33 m | +1.48 cm |

Offset differences subtract the v23 median from the v24 median over the same
eight evaluation seeds within each training seed. The median of these five
differences was −0.15 cm. Across the 15 reports, both scripted walker controls
failed every flat screen, and the scripted arena controls reproduced an idle
timeout and a four-hit knockout.

## Interpretation

The push hypothesis was refuted. Survival tied in every training seed, and
v24 had lower median offset in three of the five training seeds. The 180 N
case exhausted the resolution of forward-speed recovery for all three
families. The offset measurements also show mixed responses to continuation.

Obstacle progress provides the clearest v24 gain on this panel. Mean obstacle
distance increased in all five matched training seeds versus v23, while the
additional passes were concentrated in seeds 21–23. Seeds 24 and 25 still
failed every obstacle episode. Uneven terrain showed one additional pass for
v24 versus v23 and slightly less mean forward travel. These are descriptive
comparisons across five training seeds. The 40 rollouts per terrain include
eight repeated evaluations of each trained checkpoint.

For a follow-up benchmark, retain protocol 1 as the comparison baseline.
A separately specified obstacle difficulty ladder would help measure
progress in seeds 24 and 25, and a stronger push case could test where the
forward-speed recovery measure begins to separate policies.
