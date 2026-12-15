# v20 obstacle continuation with push exposure protected — registered evaluation

Pre-registration and decision rules: `docs/walker_learning_history.md`,
"2026-12-06 — v20 obstacle continuation with push exposure protected
(pre-registration)" and the freeze addendum (freeze commit `39f2a18`).
Training launch: `training_launch.txt` (commit `921bc34`, 2026-12-10).

## Files

- `v20_seed_<s>.json.gz`, `v20_seed_<s>.log`: output of
  `scripts/walker_v20_evaluation.py` for seeds 21–25 (v18, v20 and v19 on
  episode block `8_000_000 + 1000 * seed`, 200 episodes per condition),
  produced 2026-12-13.
- `scores.json`: output of `scripts/walker_v20_score.py` on those files,
  produced 2026-12-13.

These files were produced on 2026-12-13 and committed on 2026-12-14. Before
committing, the frozen scorer was re-run. It is unchanged since `39f2a18`.
The re-run passed every provenance check, including the registered v18 and
v19 checkpoint hashes and the local v20 hashes. Its output matched
`scores.json` byte for byte.

## Result

**Primary holds (4/5 seed wins). v20 is not adopted.** The repeated-course
check failed, and the push and uneven retention checks failed.

| Seed | Box successes v18/v20/v19 | Primary win | 3 cm course falls v18/v20/v19 |
|---|---|---|---|
| 21 | 66/160/155 | yes | 200/190/177 (below v18) |
| 22 | 161/185/191 | yes | 178/158/103 |
| 23 | 145/131/162 | no | 196/197/185 |
| 24 | 70/143/111 | yes | 200/198/195 |
| 25 | 81/110/110 | yes | 200/200/200 |

| Rule | Result |
|---|---|
| Primary | 4/5 → **holds** |
| Repeated 3 cm course | 1/5 below v18 → **fails** |
| Flat retention | 5/5 → passes |
| push_180 | +4.3 [+1.7, +6.8] points; seed 25 clearly worse → **fails** |
| push_strong | +3.6 [−0.4, +7.6]; seed 25 → **fails** |
| push_timing | +2.4 [−0.6, +5.3]; seed 25 → **fails** |
| Uneven 2.5 cm | +1.4 [−0.9, +3.7]; seeds 22 and 25 → **fails** |
| Forced lift 0.4 | −1.1 [−3.7, +1.3] → passes |

Values are v20 − v18 pooled paired fall differences, in points, with 95%
bootstrap CIs.

Pairing: two replays were unmatched under the 0.02 m proximity check: seed
21 v19 (episode 8,021,006) and seed 25 v20 (8,025,017). The verdict is the
same under the observed, all-fail and all-succeed treatments.

### Reported, not scored

- Pooled single-box success: v18 523/1,000, v20 729/1,000, v19 729/1,000.
  - v20 − v18: +20.6 [+16.7, +24.4] points.
  - v20 − v19: 0.0 [−3.6, +3.6] points.
- Push falls, v20 − v19:
  - push_180: −2.5 [−5.4, +0.4];
  - push_strong: −5.0 [−9.2, −1.1];
  - push_timing: −5.1 [−8.5, −2.0].
- Other falls, v20 − v18:
  - reverse pulse: −9.3 [−12.7, −6.1];
  - flat: −0.2 [−1.4, +1.0];
  - 2 cm course: −7.1 [−10.7, −3.3];
  - 3 cm course: −3.1 [−4.8, −1.5];
  - 10 cm course: 0.0 (every policy falls in every episode).
- Mean course displacement: v18 3.36 m, v20 4.70 m, v19 5.35 m.
- Front-face entry falls before crossing: v18 251, v20 155, v19 145.
  Falls within 60 steps after crossing: v18 99, v20 69, v19 74.
