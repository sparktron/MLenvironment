# v25 promotion decision on a fresh panel

Written before any v25 run on the Phase 3 conditions. The
[version 1 gates](../README.md) and thresholds are unchanged.

- **Candidate:** v25. **Incumbent:** v23. v24 runs as a reported comparison
  and cannot be promoted from this panel.
- **Panel:** Phase 3 protocol 2, training seeds 21–25, fresh evaluation seeds
  32001–32008. All 15 checkpoints run from one commit in a clean worktree.
- **Rule:** v25 becomes the Phase 4 incumbent only if it passes both gates.
  Otherwise v23 stays. No seeds or episodes are added afterwards. The result
  does not undo v25's adoption as the training base, which had its own
  registered rule.
- **Reproduction check:** v23 seed 21 is also rerun on the old panel
  (31001–31008) and must match its archived rows exactly.

| Prediction | Prior |
|---|---|
| v25 passes the obstacle gate | ~65% |
| v25 passes the 450 N gate | ~3% |
| v23 again misses the 450 N floor in at least two seeds | ~90% |

The 450 N prior is low because v23 missed the four-of-eight floor in three
seeds on the archived panel, and v25 fell only about 2 points less than v23 on
`push_strong` in its own evaluation. Eight episodes per seed is also a noisy
count, so matching the incumbent in every seed is hard even for an equal
policy.

## Result (2026-12-29): not promoted, v25 fails both gates

v23 stays the Phase 4 incumbent. All 15 runs used one commit
([run plan](run_plan.json)) and the rerun of v23 seed 21 matched its archived
rows exactly. Decisions are in the [gate report](gate_report.json).

| Family | Distance wins vs v23 | Ladder passes | Obstacle gate | Push survivors | Push gate |
|---|---:|---:|---|---:|---|
| v23 | Reference | 67/200 | Reference | 22/40 | Fail |
| v24 (reported) | 4/5 | 80/200 | Pass | 22/40 | Fail |
| v25 | 2/5 | 72/200 | Fail | 19/40 | Fail |

| Training seed | Obstacle mean distance v23 / v24 / v25 | 450 N survivors v23 / v24 / v25 |
|---|---:|---:|
| 21 | 8.81 / 9.27 / 7.75 m | 2/8 · 4/8 · 5/8 |
| 22 | 9.60 / 9.91 / 10.20 m | 5/8 · 4/8 · 1/8 |
| 23 | 8.97 / 8.72 / 8.21 m | 1/8 · 1/8 · 1/8 |
| 24 | 4.96 / 6.85 / 4.52 m | 6/8 · 7/8 · 5/8 |
| 25 | 5.33 / 5.87 / 5.66 m | 8/8 · 6/8 · 7/8 |

Obstacle passes out of 40 and mean distance, by height:

| Height | v23 | v24 | v25 |
|---|---:|---:|---:|
| 15 mm | 28 · 11.42 m | 33 · 12.69 m | 30 · 11.46 m |
| 20 mm | 22 · 9.70 m | 24 · 10.79 m | 20 · 9.34 m |
| 25 mm | 10 · 7.55 m | 20 · 9.31 m | 13 · 7.50 m |
| 30 mm | 7 · 6.50 m | 3 · 5.46 m | 9 · 5.69 m |
| 40 mm | 0 · 2.50 m | 0 · 2.36 m | 0 · 2.34 m |

**Obstacles.** v25 beats v23 on distance in seeds 22 and 25 only, against a
four-seed threshold. It keeps enough passes (72 against 67).

**450 N push.** v25 is below the four-survivor floor in seeds 22 and 23, and
below v23 in seeds 22, 24 and 25. v25 seed 24 also fell before the push in one
episode; that episode counts as no survivor. The same early fall appears on
flat ground, where v25 passes 39/40.

**Reading it.** This does not contradict v25's registered course result
(+0.35 boxes over v23). That used 800 stochastic episodes per seed on 3 cm
boxes. This panel uses eight deterministic episodes per seed and condition,
other box heights and closer, jittered spacing. Which difference matters was
not tested. With eight episodes, single-seed survivor counts are noisy: v23
itself went from 2/8 to 5/8 in seed 22 between the two panels.

**v24** passes the obstacle gate on this fresh panel too, with 4/5 distance
wins after 5/5 on the archived one. It fails the push gate, so it would not
have been promoted either.

**Priors.** Obstacle gate (~65%): wrong, it failed. 450 N gate (~3%): failed,
as expected. v23 below the floor in at least two seeds (~90%): yes, seeds 21
and 23.
