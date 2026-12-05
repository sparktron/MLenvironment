# Held-out swing-perturbation probe of v18 (2026-12-05)

The pre-registration is the ledger entry "2026-12-05 — Held-Out
Swing-Perturbation Probe of v18 (pre-registration)", and the result is the
entry after it. It asks whether v18's forced-lift robustness (in-distribution
for v18) carries over to swing perturbations v18 never saw in training.

**Verdict: H-swing-general holds.** The probe is valid, and v18 generalises to
all five held-out probes against v17. It also gets one weakness flag against
v14, on `reverse`.

## Result

Paired fall-rate differences in points, pooled over 5 seeds × 200 episodes,
with 95% bootstrap intervals (`scores.json`).

| Rule | Measure | Value | Outcome |
|---|---|---|---|
| 0. Validity | `trained` v18 − v17 | −34.5 [−37.6, −31.3] | valid |
| 1. Primary | held-out v18 − v17 | −17.1 [−18.5, −15.6]; v18 fewer falls in 5/5 seeds | **holds** |
| 2. Per probe | v18 − v17 upper end below 0 | 5/5 probes | generalises to all |
| 3. Weakness | v18 − v14 lower end above +5 | `reverse` +8.8 [+5.4, +12.3] | **1 flag** |

Pooled falls out of 1,000 episodes per probe:

| Probe | v14 | v17 | v18 | v18 − v17 | v18 − v14 |
|---|---|---|---|---|---|
| `none` | 62 | 28 | 18 | −1.0 [−2.3, +0.3] | −4.4 [−6.1, −2.8] |
| `trained` | 247 | 437 | 92 | −34.5 [−37.6, −31.3] | −15.5 [−18.5, −12.3] |
| `dose_0.7` | 707 | 903 | 625 | −27.8 [−30.8, −24.7] | −8.2 [−11.8, −4.5] |
| `late` | 95 | 162 | 47 | −11.5 [−14.0, −8.9] | −4.8 [−7.0, −2.6] |
| `reverse` | 201 | 347 | 289 | −5.8 [−9.4, −2.2] | **+8.8 [+5.4, +12.3]** |
| `stance` | 104 | 238 | 165 | −7.3 [−10.1, −4.3] | +6.1 [+3.2, +8.9] |
| `hip_only` | 396 | 729 | 399 | −33.0 [−36.7, −29.3] | +0.3 [−3.9, +4.4] |
| Held-out total | 1,503 | 2,379 | 1,525 | −17.1 [−18.5, −15.6] | +0.4 [−1.1, +1.9] |

Falls per seed (v14/v17/v18):

| Seed | `none` | `trained` | `dose_0.7` | `late` | `reverse` | `stance` | `hip_only` |
|---|---|---|---|---|---|---|---|
| 21 | 22/3/8 | 36/102/22 | 100/196/160 | 26/31/14 | 56/90/130 | 30/12/26 | 76/172/55 |
| 22 | 8/0/1 | 34/62/31 | 113/161/145 | 17/40/17 | 14/9/10 | 20/21/26 | 67/182/138 |
| 23 | 17/6/0 | 37/46/6 | 130/189/78 | 18/17/7 | 34/83/17 | 15/17/13 | 85/150/77 |
| 24 | 12/16/5 | 84/59/15 | 177/157/64 | 23/33/6 | 77/34/59 | 21/27/22 | 77/83/38 |
| 25 | 3/3/4 | 56/168/18 | 187/200/178 | 11/41/3 | 20/131/73 | 18/161/78 | 91/142/91 |

## Reading

- **Against v17, the registered reference, v18 is better on every held-out
  probe.** The pooled gain does not depend on any one seed: dropping each
  seed in turn leaves v18 − v17 between −14.8 and −19.4 points, every
  interval below −13 (unregistered sensitivity check).
- **Against v14, v18 has no net held-out gain** (+0.4 [−1.1, +1.9]). v17
  was worse than v14 on every perturbed probe (+6.7 to +33.3 points). So
  most of v18's held-out gain over v17 recovers v17's regression; it does
  not add robustness beyond v14. v18 beats v14 near the trained pulse
  (`dose_0.7` −8.2, `late` −4.8), ties on `hip_only`, and is worse on the
  two probes furthest from training: `reverse`, flagged at +8.8, and
  `stance`, +6.1 but not flagged (lower end +3.2).
- **The per-seed picture is mixed.** Held-out v18 − v14 per seed: 21 +9.7,
  22 +10.5, 23 −9.0, 24 −18.6, 25 +9.6. Seed 25's v17 collapses on `stance`
  (161/200), which inflates the pooled v18 − v17 on that probe. `reverse` is
  worse than v17 in seeds 21 and 24.
- **The mechanism claim fits only in part.** v18 learned more than a reflex
  to one offset: it holds at a higher dose and later timing and on a
  different direction (`hip_only`). But a pulse that drives the foot *down*
  (`reverse`) or hits the stance leg is where it is weakest. This matches the
  pre-calibration smoke run (6/6 falls at reverse 0.4).

## Priors against outcome

| Prediction | Prior | Outcome |
|---|---|---|
| Valid | ~95% | yes |
| Primary holds | ~45% | yes |
| Generalises: `late` / `hip_only` / `dose_0.7` / `reverse` / `stance` | 65 / 55 / 25 / 25 / 35% | yes on all five |
| At least one weakness flag | ~40% (`dose_0.7` likeliest) | yes, on `reverse`; `dose_0.7` beat v14 |

The priors underrated v18 against v17. The miss is the same in each case:
the priors were anchored on v18's smoke falls at doses outside the
registered range, not on how weak v17 is relative to v14.

## Decision (as registered)

The primary holds on at least three probes, so the next walker arm targets
**obstacles**, the remaining unsolved condition. The `reverse` weakness is
recorded in STATUS as a known weakness of the adopted walker. It does not
revisit v18's adoption: no policy was selected on these perturbations.

## Limits

- Flat terrain, action-space pulses only, stochastic actions. Pushes,
  uneven ground and obstacles under these pulses were not tested.
- The registered reference (v17) is weak on every perturbed probe relative to
  v14, so "beats v17" is a low bar. The v18 − v14 columns were reported, not
  scored.
- `dose_0.7` saturates v17 (903/1,000), so that contrast mostly asks whether
  v18 survives at all.
- The doses were calibrated on v14 and v17 (disclosed in the
  pre-registration), and two v18 smoke numbers were seen before the rules
  were fixed.

## Files

- `probe_seed_<s>.json.gz`: per-episode records (episode seed, steps, return,
  fell, pulse steps, termination reason) for v14, v17 and v18 × 7 probes,
  with checkpoint and normalizer SHA-256s.
- `probe_seed_<s>.log`: per-probe summaries as they ran.
- `probe_run.txt`: commit, start/finish times, command and exit status of the
  recorded run.
- `scores.json`: output of `scripts/walker_swing_probe_score.py`.
- `launch.txt`: launch record of an **earlier identical run** (13:06Z, same
  commit eb8aef7, output to the gitignored `outputs/_reports/`), which also
  scored "holds". Its five records are identical to the recorded run's, so
  this is a deterministic replication, not a second draw to choose from.

## Reproduce the score

```bash
PYTHONPATH=scripts python scripts/walker_swing_probe_score.py \
    --dir docs/experiments/v18_swing_probe_2026-12-05 \
    --out docs/experiments/v18_swing_probe_2026-12-05/scores.json
```
