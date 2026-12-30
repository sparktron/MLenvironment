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
