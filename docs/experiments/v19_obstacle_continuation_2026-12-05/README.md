# v19 obstacle continuation from v18 (2026-12-05)

The pre-registration is the ledger entry "2026-12-05 — v19 obstacle
continuation from v18 (pre-registration)". The evaluator freeze, the
timing correction, the pairing deviation and the result follow it as
separate entries.

**Verdict: primary inconclusive (3/5 seed wins); v19 is not adopted.** v19
crosses a single 3 cm box much more often than v18, and it falls less on the
2 cm and 3 cm courses. But it regresses on all three push tests and on forced
lift, so four of the five pooled retention checks fail. The verdict is the
same under all three treatments of the two unmatched replays (see
[Deviation](#deviation)). v18 remains the adopted walker.

## Result

| Rule | Measure | Outcome |
|---|---|---|
| Primary | v19's Wilson success interval above v18's in 3/5 seeds (21, 22, 24) | **inconclusive** |
| Repeated course | v19's 3 cm fall interval below v18's in 3/5 seeds (21, 22, 23) | passes |
| Flat retention | falls within +10 points and displacement ≥ 90%, same seed | 5/5, passes |
| push_180 | +5.9 [+3.2, +8.5] points; seeds 22, 25 clearly worse | **fails** |
| push_strong | +11.9 [+7.8, +15.8]; seeds 22, 25 clearly worse | **fails** |
| push_timing | +9.2 [+6.2, +12.2]; seeds 22, 23, 25 clearly worse | **fails** |
| uneven 2.5 cm | −2.7 [−4.7, −0.7]; no seed clearly worse | passes |
| forced lift 0.4 | +13.6 [+10.7, +16.4]; seeds 21, 22 clearly worse | **fails** |
| Adoption | all of the above | **not adopted** |

The retention rows are pooled paired fall differences, v19 − v18, in
percentage points, with 95% bootstrap intervals. A row passes when the upper
end is at most +5 and no seed is clearly worse.

Reported, not scored (pooled over 1,000 episodes per policy):

| Measure | v18 | v19 | v19 − v18 |
|---|---|---|---|
| Single-box successes | 538 | 723 | +18.5 [+14.8, +22.5] |
| Crossed the box | 652 | 781 | |
| Fell within 60 steps after crossing | 114 | 58 | |
| Fell before crossing, entry contact | 262 | 163 | |
| First contact `toe_entry` | 201 | 163 | |
| 2 cm course falls | | | −23.2 [−26.7, −19.6] |
| 3 cm course falls | | | −10.3 [−12.3, −8.3] |
| 10 cm course falls | 1,000 | 1,000 | 0.0 |
| 3 cm course distance (m, mean of seeds) | 3.47 | 5.37 | |
| Flat falls | | | +0.5 [−0.7, +1.8] |
| Reverse pulse falls | | | −3.2 [−6.5, 0.0] |

Per seed, v18/v19 (falls out of 200; box = successes; `*` v19 clearly
better, `!` v19 clearly worse):

| Seed | Box | 3 cm course | push_180 | push_strong | push_timing | Lift 0.4 | Uneven | Flat | Reverse |
|---|---|---|---|---|---|---|---|---|---|
| 21 | 79/150* | 200/183* | 29/20 | 83/77 | 29/34 | 17/78! | 19/7 | 11/6 | 124/41 |
| 22 | 168/189* | 168/100* | 14/40! | 81/116! | 26/56! | 26/73! | 2/3 | 0/4 | 10/6 |
| 23 | 147/155 | 197/185* | 12/25 | 66/91 | 14/38! | 8/17 | 1/5 | 2/3 | 29/14 |
| 24 | 51/117* | 200/194 | 9/11 | 45/48 | 16/19 | 8/12 | 46/13* | 4/3 | 74/23 |
| 25 | 93/112 | 200/200 | 7/34! | 24/86! | 6/36! | 24/39 | 6/19 | 1/7 | 40/161 |

## Reading

- **Obstacle exposure works on obstacles.** Pooled single-box success rises
  from 53.8% to 72.3%. v19 is ahead in every seed and clearly ahead in
  three. Both kinds of box failure drop: pre-crossing falls after
  front-face entry contact (262 to 163) and falls after crossing (114 to
  58). The 2 cm course improves in all five seeds. The repeated 3 cm course
  still ends in a fall in most episodes (862 of 1,000 for v19), but v19
  walks 55% further on it. 10 cm stays unsolved in every episode, as
  expected.
- **It costs push and lift robustness.** The push regressions sit in the
  seeds with the smallest box gain: 22 (+21), 23 (+8) and 25 (+19), against
  +71 and +66 in seeds 21 and 24. Forced lift breaks the pattern: seed 21
  regresses most there (17 to 78). Seed 25 is the clearest
  case, with no box win and three push regressions; it also collapses on the
  reverse pulse (40 to 161), unlike every other seed. Push exposure fell from
  half to a third of training episodes. The forced-lift regression is
  larger than any push regression, even though the swing perturbation was
  unchanged in training.
- **v18's single-box rate (53.8%) is well above v14's 39%.** The prior that
  v18's shorter step would catch the front face more often was wrong.
- **Flat walking is unharmed and faster.** v19 travels 10–23% further on flat
  ground in every seed, with no change in flat falls.

## Priors against outcome

| Prediction | Prior | Outcome |
|---|---|---|
| Primary holds (4–5 wins) | ~50% | no, 3 wins |
| Primary refuted (0–1 wins) | ~20% | no |
| Repeated course passes | ~50% | yes, 3/5 |
| Flat retention passes | ~85% | yes, 5/5 |
| All five pooled retention conditions pass | ~55%, push_strong likeliest to fail | no; push_strong, push_180, push_timing and lift fail |
| v19 adopted | ~25% | no |
| Reverse interval includes 0 | ~65% | yes, barely (upper end 0.0) |
| v18 single-box success below 39% | ~55% | no, 53.8% |

The priors underrated the retention cost. They expected push_strong to be
the one marginal failure, not a broad regression that also hits forced lift.

## Deviation

The frozen scorer refused to score: 2 of 2,000 single-box replays failed the
flat-arm pairing check (seed 21 v18, episode 6021195; seed 22 v19, episode
6022004). Both are deterministic near-contacts inside Bullet's collision
margin, before the first reported contact manifold
(`evaluation_run.txt`). The ledger entry "2026-12-06 — v19 scoring: pairing
deviation registered before scoring" fixed the treatment before any score
was computed (commit e454817). Each replay is scored by its observed outcome,
with all-fail and all-succeed as bounds. The verdict is identical under all
three (3 wins, inconclusive, not adopted). See `scores.json` →
`deviation`.

## Limits

- One continuation length (5M steps) and one terrain mix. The comparison
  measures the whole continuation: more updates and a changed terrain
  proportion, not obstacles alone.
- The single box and the courses use 3 cm, held out from 2.5 cm training.
  No 10 cm claim was made.
- Stochastic actions; frozen normalizers; training perturbation off.

## Files

- `training_launch.txt`, `training_complete.txt`, `training_aggregate.csv`:
  training provenance and final checkpoint hashes.
- `evaluation_launch.txt`, `evaluation_run.txt`: evaluation provenance and
  the pairing refusal.
- `v19_seed_<s>.json.gz`: per-episode records for v18 and v19 (transfer,
  forced lift, single box with flat arm, reverse pulse), with checkpoint and
  normalizer hashes.
- `v19_seed_<s>.log`: progress as it ran.
- `scores.json`: output of `scripts/walker_v19_score_deviation.py`.

## Reproduce the score

```bash
PYTHONPATH=scripts python scripts/walker_v19_score_deviation.py \
    --dir docs/experiments/v19_obstacle_continuation_2026-12-05 \
    --out docs/experiments/v19_obstacle_continuation_2026-12-05/scores.json
```
