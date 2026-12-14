# v21 matched obstacle continuation

## Training

Both arms exited successfully. All ten runs logged exactly 2,500,608
push transitions. The control encountered 93,297 push pulses and the
teacher arm encountered 93,433. The transition budget was fixed. Pulse
counts can differ when episode lengths differ.

`training_launch.txt` records the software versions, source hashes and
commands. `training_complete.txt` records the launcher result and per-run
counts. `checkpoints.json` records the checkpoint and normalizer hashes
for each v18, control and teacher evaluation.

## Evaluation freeze

The [decision ledger](../../walker_learning_history.md) fixes the gates.
The frozen evaluator uses the existing transfer protocol for flat, uneven,
all three push tests and the repeated 3 cm course. The 3 cm course also uses
the existing per-box trace. For forced lift it applies the registered
dose 0.4, eight-step lift-off pulse on flat. A discarded no-pulse episode
on the preceding seed warms the evaluator before each lift probe.
Training perturbations are disabled.

Each policy in each seed uses 200 episodes on the registered block,
`9_000_000 + 1000 * seed` through that value plus 199. The scorer verifies
the recorded checkpoint hashes, episode seeds, counts, and identical
course layouts before applying the registered rules. It reports the
teacher-minus-control difference, each arm's comparison against v18,
and per-box reach, clearance, and terminal locations.

Smoke validation ran seed 21 of all three policies on two episodes per
condition from an off-registration block. The course layouts matched
and the scorer accepted the data structure. No smoke performance is
used in the registered result.

```bash
source .venv/bin/activate
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH=scripts
out=docs/experiments/v21_obstacle_matched_2026-12-13
python scripts/walker_v21_evaluation.py --seed 21 --policy v18 --out "$out/seed_21_v18.json.gz"
# Repeat for policies control and teacher and seeds 21–25.
python scripts/walker_v21_score.py --dir "$out"
```

## Results

All 15 evaluation files completed on the frozen evaluator (`ccba9d0`).
The scorer reproduced `scores.json` from the raw files, verifying the
checkpoint hashes, paired episode seeds and matching course layouts.
Each column below has 1,000 episodes per condition.

| Condition | v18 falls | Control falls | Teacher falls | Teacher minus v18, percentage points (95% CI) |
|---|---:|---:|---:|---:|
| 180 N push | 62 | 220 | 50 | −1.2 [−3.3, +0.9] |
| Strong push | 322 | 490 | 300 | −2.2 [−6.0, +1.4] |
| Faster push schedule | 106 | 258 | 91 | −1.5 [−4.0, +0.9] |
| Flat | 16 | 67 | 15 | −0.1 [−1.1, +0.9] |
| Uneven | 61 | 182 | 53 | −0.8 [−2.8, +1.2] |
| Forced lift | 102 | 210 | 84 | −1.8 [−4.0, +0.4] |
| Repeated 3 cm course | 970 | 936 | 954 | −1.6 [−3.2, −0.1] |

**Teacher effect holds.** The teacher reduced 180 N falls by 17.0
percentage points versus the control (95% CI −20.0 to −14.1). It passed
all push retention checks against v18, with no seed clearly regressing.
It also passed flat, uneven and forced-lift retention.

**Neither arm meets the obstacle adoption gate.** The teacher met the
per-seed course criterion in 0/5 seeds and the control in 1/5. Each needed
3/5. Mean boxes cleared were 1.58 for v18, 2.66 for control and 1.89
for teacher. Mean course displacement was 3.35 m, 4.60 m and 3.70 m,
respectively. v18 remains the adopted walker.

### Interpretation

Action matching preserved push recovery at this training budget. The
teacher learned some course progress while retaining v18's other skills.
It cleared fewer boxes than the matched control, which is consistent with
a trade-off between retention and obstacle learning at the tested matching
strength. This test estimates the effect of the auxiliary update regimen
as a package. It does not isolate matching strength or establish how a
different schedule would perform.
