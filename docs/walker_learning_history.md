# Walker Learning Experiment History

This is the canonical, append-only account of how the walker training process
evolves. It records what was changed, what worked, what failed, and what each
result justified doing next. The purpose is not only reproducibility; it is to
preserve enough reasoning to teach the process after robust walking is solved.

Detailed commands, study definitions, and complete tables remain in
[`learning_quality_studies.md`](learning_quality_studies.md). Phase-specific
design details live in the
[`walker gait-coordination plan`](plans/2026-07-26-walker-gait-coordination.md).
Generated `state.json`, `report.json`, checkpoints, TensorBoard logs, and videos
live under the ignored `outputs/` tree.

## Definition Of Success

A preset is not considered solved because one rollout looks good or an
aggregate mean is high. The final gate is frozen:

- at least 760 mean episode steps;
- at most 10% falls;
- at least 3 m forward displacement;
- peak torso height below 1 m;
- legitimate locomotion rather than standing, sliding, launching, going prone,
  or exploiting contact telemetry;
- all required seeds and flat, uneven, obstacle, and push-recovery evaluations
  pass.

Evidence readiness and behavioral promotion are separate. Completing the
requested seeds and budgets makes a study evidence-ready; only passing every
behavioral gate makes it promotion-ready.

## Experimental Method That Emerged

1. Establish a zero-action baseline and evaluate both deterministic and
   stochastic policy modes.
2. Render representative rollouts. Metrics alone cannot distinguish walking
   from standing, sliding, launching, or lying on terrain.
3. Instrument the suspected bottleneck before shaping it.
4. Change one causal factor at a time and keep unrelated physics, seeds,
   rollout size, optimizer schedule, and gates fixed.
5. Use a short single-seed run only as a rejection screen. It can stop a bad
   idea but cannot promote one.
6. Replicate a survivor across at least three fixed seeds.
7. Reject the candidate if any seed fails; do not hide failures in the mean.
8. Extend training and run transfer environments only after the fixed
   multi-seed gate passes.
9. Change a shipped preset only after the final promotion gate passes.

## Chronological Decision Ledger

### 2026-07-19 — Validate the study machinery

**Question:** Can the framework run resumable, multi-seed walker comparisons
and produce diagnostics suitable for promotion decisions?

**Change:** Added the `quality-study` workflow with saved identity, atomic
state, deterministic/stochastic evaluation, a zero-action baseline, transfer
environments, and separate evidence and promotion readiness.

**Observed result:** The deliberately small 10k preliminary study completed,
but 53 of 60 terrain evaluations were `untrained_equivalent`.

**What worked:** The experimental machinery produced comparable, resumable
evidence and correctly refused to promote an under-budget result.

**What failed:** No candidate learned meaningful behavior at the smoke budget.

**Decision:** Keep the workflow, not the policies. Run promotion-scale evidence
before changing defaults.

### 2026-07-25 — First promotion-scale walker matrix

**Question:** Do the existing reward and terrain curricula produce robust
walking at 300k steps?

**Change:** Trained five candidates over seeds 0–2 and evaluated all
terrain/seed combinations with 20 deterministic and stochastic episodes.

**Observed result:** All 15 runs and 60 diagnostics completed, but every
diagnostic was `untrained_equivalent`. The leading `rebalanced_flat` candidate
averaged 117.9 stochastic steps, 78.3% falls, and 1.18 m displacement. Zero
action survived 800 steps. One rendered seed moved 3.01 m in 223 steps and then
fell.

**What worked:** Forward stepping was physically possible, and peak height near
0.71 m ruled out a launch exploit.

**What failed:** Movement was far less stable than doing nothing. The study
also compared candidates with very different PPO rollout/update counts:
single-env runs received hundreds of updates while 24-env candidates received
about ten.

**Decision:** Do not increase the budget or compare algorithms yet. First
equalize rollout size and optimizer exposure.

**Lesson:** A completed large run can reveal a methodological failure rather
than a policy winner. Fix the comparison before interpreting rankings.

### 2026-07-26 — Equalize PPO exposure

**Question:** Was the poor result mainly caused by unequal PPO rollout and
update schedules?

**Change:** Restricted the focused matrix to plausible candidates and gave all
of them 24 environments, 128 steps per environment, and batch size 256.

**Observed result:** The comparison became fair, but no candidate passed.
`curriculum_flat` led with 177.6 deterministic steps, 73.3% falls, and 0.59 m
displacement; its stochastic policy averaged 107.8 steps and 75% falls.

**What worked:** The confound was removed, making later conclusions credible.

**What failed:** Equalized PPO exposure alone did not produce robust
locomotion.

**Decision:** Stop treating more training of the same unstable movement policy
as the next step. Learn balance first.

### 2026-07-26 — Close a termination loophole and isolate balance

**Question:** Can the walker first learn a stable upright policy under the
explicit Atlas-class physics?

**Change:** Rendering exposed a policy lying on raised terrain without
terminating. Torso contact was extended from the ground plane to all terrain
bodies. The balance-first preset then used the explicit 28 kg torso, a
restricted action scale, zero target velocity, stronger balance/fall terms,
and behavior-gated curriculum advancement. Reward, contact, action, tilt, and
termination telemetry were added.

**Observed result:** Deterministic policies stood for 800 steps, but stochastic
evaluation remained poor: the base candidate averaged 275 steps with 100%
falls, and the conservative candidate averaged 405 steps with 85% falls.

**What worked:** The false survival exploit was removed. The environment could
now measure real upright balance, and deterministic standing became reliable.

**What failed:** Deterministic evaluation hid severe stochastic instability.

**Decision:** Keep the environment fix and telemetry. Investigate exploration
variance and action range before adding forward motion.

**Lesson:** Always render, and always evaluate both action modes. A stable
deterministic mean does not imply a usable stochastic PPO policy.

### 2026-07-26 — Exploration-noise balance screen

**Question:** Is excessive stochastic action variance preventing the learned
balance policy from surviving?

**Change:** Compared initial PPO log standard deviation, entropy coefficient,
and restricted initial action scale while freezing curriculum progression.

**Observed result:** The `balance_low_std_conservative` combination
(`log_std_init: -1.5`, `ent_coef: 0`, initial action scale 0.15) reached 800
stochastic steps with 0% falls. The higher-variance candidates remained
unstable.

**What worked:** Lower initial exploration variance plus a conservative action
range solved the balance stage without changing physics.

**What failed:** Balance did not itself create locomotion; the winning policy
moved -0.25 m.

**Decision:** Promote this checkpoint only to a separate low-velocity walking
stage, not to a shipped locomotion preset.

**Lesson:** Stage incompatible objectives. First make exploration safe enough
to retain balance, then introduce movement.

### 2026-07-26 — Low-velocity continuation and independent replication

**Question:** Can stable balance be converted into legitimate forward motion
with a small velocity target?

**Change:** Continued the balance winner with a 0.15 m/s target. After a
successful seed-13 screen, repeated the complete balance-plus-motion process
independently for seeds 21–23.

**Observed result:** Seed 13 reached 675 stochastic steps, 25% falls, and
1.12 m. The independent seeds averaged 700 steps, 18.3% falls, and 0.93 m:
seed 21 moved 0.76 m, seed 22 moved 1.60 m, and seed 23 moved 0.44 m. Rendering
showed a real small alternating-foot shuffle, not sliding or launching.

**What worked:** The staged method converted stable standing into legitimate
forward motion, and balance generalized across seeds.

**What failed:** Displacement was strongly seed-sensitive.

**Decision:** Preserve the staged balance method. Test narrower velocity
reward discrimination using seed-matched continuation checkpoints.

### 2026-07-26 — Velocity-reward continuation matrix

**Question:** Will a narrower velocity reward or stronger forward reward make
the shuffle reproduce across seeds?

**Change:** Compared velocity sigmas 0.15 and 0.10, plus sigma 0.15 with the
forward-velocity weight increased from 1.0 to 1.5.

**Observed result:** Sigma 0.10 ranked first at 703 mean steps, 20% falls, and
0.90 m, but only seed 22 passed. The stronger forward weight reduced mean
displacement to 0.73 m.

**What worked:** Narrowing sigma to 0.10 was directionally better and provided
the source checkpoints for the gait study.

**What failed:** More scalar forward-reward weight made locomotion worse, and
no velocity variant generalized.

**Decision:** Do not keep increasing forward-reward weight. Instrument gait
structure and test contact-based shaping.

### 2026-07-26 — Gait telemetry and structural shaping

**Question:** Is the policy failing because its compact shuffle lacks
repeatable alternating-foot structure?

**Change:** Added support fractions, debounced touchdowns, alternating
touchdowns, pelvis progress per alternating touchdown, stance-foot slip,
flight, same-foot sequence, and action-delta telemetry. Added zero-default
alternating-progress and stance-slip reward terms. Frozen gait gates included
at least 15 alternating touchdowns per 100 steps, at least 0.003 m progress per
alternating touchdown, at most 0.18 m/s stance slip, at most 22% flight, and no
mean same-foot sequence above 5.

**Observed result:** All four variants survived the seed-22 50k rejection
screen, but the apparent differences were too small for selection. In the
three-seed 150k matrix, slip-only was closest:

| Seed | Steps | Falls | Displacement | Stance slip | Result |
|---:|---:|---:|---:|---:|---|
| 21 | 733 | 10% | 1.52 m | 0.190 m/s | failed slip |
| 22 | 793 | 5% | 2.00 m | 0.140 m/s | passed |
| 23 | 738 | 10% | 1.26 m | 0.178 m/s | passed |

Five-rollout stochastic rendering of seeds 21 and 22 showed upright, compact
alternating motion without a visible exploit. The selected rollouts survived
800 steps and moved 2.04 m and 2.01 m. Seed 22 also fell after 90 and 121 steps
in two samples, while its deterministic policy averaged only 361 steps with
70% falls.

**What worked:** Gait telemetry made the compact shuffle measurable. Slip
weight 0.5 produced the closest multi-seed candidate, and two seeds passed the
complete intermediate gate.

**What failed:** No structural variant passed every seed. Alternating-progress
shaping did not create long strides, and the strongest stochastic seed had a
collapsed deterministic mean.

**Decision:** Do not promote or start transfer evaluation. Use seed 21 as the
rejection screen for slightly stronger slip penalties while holding the
0.18 m/s ceiling fixed.

### 2026-07-26 — Stronger stance-slip rejection screen

**Question:** Can a modestly stronger slip penalty bring seed 21 under the
frozen slip ceiling without losing forward progress?

**Change:** Tested weights 0.75 and 1.0 for 50k continuation steps on seed 21.
No gate or threshold changed after observing the results.

| Weight | Steps | Falls | Displacement | Stance slip | Result |
|---:|---:|---:|---:|---:|---|
| 0.75 | 682 | 20% | 0.967 m | 0.1794 m/s | failed displacement |
| 1.0 | 729 | 20% | 1.093 m | 0.18065 m/s | failed slip |

**What worked:** The rejection screen cheaply eliminated both candidates
before a three-seed run. Weight 0.75 reduced mean slip below the ceiling.

**What failed:** The improvement came with insufficient displacement. Weight
1.0 missed the slip ceiling even though it was close; rounding or loosening
the frozen threshold would have biased selection after the fact.

**Decision:** Reject both. Do not run the conditional seeds 21–23 × 150k,
300k extension, or transfer suite. Do not test still larger slip penalties
without a new measured mechanism.

**Lesson:** A near miss is still a miss when the threshold was frozen in
advance. Rejection screens save compute only when their failures are honored.

## Current State Of Knowledge

### Changes supported by evidence

- Terrain-aware torso contact prevents false survival and must remain.
- Equal rollout/update exposure is required for fair PPO comparisons.
- Deterministic and stochastic evaluation plus rendering are both necessary.
- Low initial PPO variance and a conservative action range produce robust
  balance.
- Staging balance before velocity produces legitimate forward shuffling.
- Velocity sigma 0.10 is better than the tested 0.15 alternatives.
- Stance-slip weight 0.5 is the closest tested structural candidate, but it is
  not promotion-worthy.
- Fixed per-seed gates and rejection screens prevent attractive outliers from
  becoming defaults.

### Approaches rejected by current evidence

- More training of the original unstable curricula without fixing comparison
  or stability problems.
- Selecting policies from deterministic evaluation alone.
- Treating one good seed, one long rollout, or an aggregate mean as promotion.
- Increasing forward-velocity weight to 1.5.
- Increasing stance-slip weight to 0.75 or 1.0.
- Loosening the 0.18 m/s slip threshold after a near miss.
- Running transfer or algorithm comparisons before multi-seed locomotion
  passes.

### Next hypothesis, not yet evidence

At 60 Hz, 800 steps last about 13.3 seconds. The current 0.15 m/s target
corresponds to about 2.0 m over a full episode, matching the observed ceiling;
3 m requires approximately 0.225 m/s. The next isolated test should therefore
keep slip weight 0.5 and the frozen gait gates while ramping the target velocity
from 0.15 toward 0.225–0.25 m/s. Before adding more gait reward, telemetry
should distinguish true strides from rapid contact chatter by measuring swing
duration, foot clearance, cadence, and stride length.

This is a hypothesis and planned diagnostic direction, not a successful
change. It belongs in the supported list only after passing the same rejection,
multi-seed, and transfer process.

## 2026-07-26 — Velocity Ramp And Qualified-Swing Telemetry

**Question:** Can a higher staged velocity target improve displacement without
breaking the frozen slip and gait limits, and does any gain reflect longer
steps rather than contact chatter?

**Change:** Added reward-agnostic stride length, swing-duration, swing-clearance,
qualified-touchdown, and cadence telemetry. Added a seed-matched rejection
study that holds the 0.5 stance-slip penalty and every other training setting
fixed, comparing 0.15 m/s with a linear 0.15--0.25 m/s ramp.

**Decision rule:** Reject the ramp if it misses any existing behavior or gait
gate, including the 0.18 m/s slip ceiling, or if it gains less than 0.25 m of
mean stochastic displacement over control. The planned 50k seed-21 run is a
screen only. A survivor, and only a survivor, proceeds to seeds 21--23 at
150k; sustained-swing touchdown progress is deferred unless telemetry shows
faster shuffling rather than longer strides.

**Observed result:** The corrected 50k screen rejected the candidate. At its
0.25 m/s final target, stochastic displacement rose from 0.104 m (control) to
0.200 m, a +0.097 m change below the frozen +0.25 m materiality rule. The ramp
also averaged 666 steps and 35% falls, missing the 1 m displacement and 30%
fall gates. Slip was compliant (0.156 m/s), but stride length (10.88 mm), swing
duration (41.5 ms), and clearance (0.66 mm) were not above control (10.94 mm,
43.4 ms, and 0.70 mm).

**Decision:** Reject the ramp. Do not run seeds 21--23 × 150k, 300k, or
transfer testing; do not add the conditional swing-gated touchdown reward.

## 2026-07-26 — Sustained-Swing Touchdown Progress Screen

**Question:** Does rewarding forward progress only at an alternating touchdown
after a sufficiently long, clear airborne swing turn the compact shuffle into
longer forward stepping?

**Calibration and change:** Collected 3,155 individual stochastic touchdown
events from the seed-21 fixed-target control. The event-level p75 thresholds
were 50 ms duration and 0.492 mm clearance; the candidate used 50 ms and 0.5
mm. It retained target velocity 0.15 m/s, stance-slip weight 0.5, physics,
optimizer, and all gates. The new bounded progress term fired only when both
thresholds and ordered touchdown alternation were satisfied.

**Observed result:** At 50k continuation steps, stochastic displacement was
0.260 m versus 0.104 m for the paired control (+0.157 m). The candidate had
736 steps, 25% falls, 0.159 m/s stance slip, 17.01 alternating touchdowns per
100 steps, and 0.00093 m progress per alternating touchdown. It missed the
frozen +0.25 m paired improvement, 1 m displacement, and 0.003 m progress
floors.

**Decision:** Reject. Do not run seeds 21--23, 300k, transfer, or algorithm
comparisons. Artifacts: `outputs/quality_studies_walker_swing_touchdown_20260726`.

## 2026-07-26 — Touchdown Placement Telemetry

**Question:** Does a sustained touchdown landing farther ahead of the pelvis
predict progress before the next touchdown, enough to justify a placement term?

**Observed result:** The seed-21 fixed-target control produced 578 calibrated
sustained-event pairs. Foot lead and pelvis progress to the next touchdown had
Pearson correlation -0.054 (mean lead -1.16 mm; mean next-touchdown progress
7.21 mm).

**Decision:** Reject the mechanism before training. A foot-placement reward is
not justified; no 50k candidate was run.

## 2026-07-26 — Stance-Phase Telemetry

**Question:** Do longer, low-slip touchdown-to-liftoff stances with greater
pelvis advance predict displacement strongly enough to justify a push-off term?

**Observed result:** Across 3,985 completed stances in 20 seed-21 fixed-target
control episodes, episode-average stance advance correlated with displacement
at 0.705. Duration correlated at -0.492 and mean stance-foot slip at 0.308;
the low-slip, longer-advance condition was not met.

**Decision:** Reject before training. Stance advance alone is too close to the
outcome to serve as a new mechanism, and the remaining predictors contradict
the proposed reward direction. No 50k candidate was run.

## 2026-07-26 — Correction: The Frozen Gait Gate Certified Contact Chatter

This is a dated correction to the gait thresholds frozen earlier on 2026-07-26,
filed under the rule that a wrong historical value is corrected by appending
rather than by rewriting. No earlier observation is retracted.

**What was wrong:** the gait gate was calibrated as "at least as good as the
measured baseline" (at least 15 alternating touchdowns per 100 steps, at most
22% flight). The baseline it was calibrated from was itself the pathology. One
gait cycle produces two alternating touchdowns, so at 60 Hz control the rate is
`3.33 × cycle_frequency_Hz`. The baseline's 17–20 touchdowns per 100 steps is
therefore a **5–6 Hz gait cycle** — roughly five times human cadence — paired
with 10.9 mm strides and 0.7 mm of foot clearance. That is contact chatter, not
stepping. A floor of 15 demanded chatter, and a genuine 1 Hz gait produces about
3.3 touchdowns per 100 steps, so real walking would have **failed** the gate by
roughly a factor of five.

**What this does and does not invalidate.** Every rejection in the preceding
five entries was decided on displacement, fall rate, stance slip, the paired
+0.25 m improvement rule, or a correlation analysis — **none was decided by the
cadence floor**. Those decisions stand, and the placement (r = −0.054) and
stance-phase (r = 0.705 / −0.492 / 0.308) analyses are independent of the gate
entirely. The defect is that the gate never *discriminated*: every candidate
chattered, so every candidate satisfied it. It reported that gait structure was
acceptable while stride length sat at 11 mm, which pointed five consecutive
experiments at displacement and slip shaping instead of at the stride collapse.
The variant ranking made this worse by scoring `+ cadence / 100`, so a faster
shuffle out-ranked longer stepping by construction.

**Supporting measurement (open loop, no learning):** a scripted sinusoidal hip
and knee gait was commanded at this study's own `action_scale: 0.25` and
`position_gain: 0.1`.

| action_scale | position_gain | foot clearance |
|---:|---:|---:|
| 0.25 | 0.1 | 33.7 mm |
| 0.5 | 0.3 | 55.2 mm |
| 1.0 | 1.0 | 170.9 mm |

All rollouts fell within about a second, as an open-loop gait on a 65.9 kg
biped should — this measures actuator capability, not balance. The conclusion is
narrow and important: the actuator lifts a foot **33.7 mm at the exact settings
where the learned policy achieves 0.7 mm**, a factor of 48. Control authority
is not the constraint. Flight fractions of 0.17–0.56 were also observed, so the
former 22% ceiling was below what a commanded gait naturally produces.

**Change:** `WALKER_GAIT_GATE` in `quality_study.py` now requires a cadence
*band* of 1.5–8.5 alternating touchdowns per 100 steps (cycle frequency
0.45–2.5 Hz), a mean stride of at least 0.10 m, mean foot clearance of at least
0.02 m, at least 0.05 m of progress per alternating touchdown, and at most 60%
flight. The ranking score drops its cadence term in favour of stride length and
clearance, which are monotonic in walking quality. `max_stance_slip_speed`
remains **unchanged at 0.18 m/s** because it was measured in the 0.1 m/s regime
and no faster reference gait has been measured; it must be recalibrated from
measurement, not raised by guess, before it gates a faster candidate.

**Decision:** treat gait *structure* as the open problem and stride length as
the primary quantity. Do not resume reward-structure ablations under the old
thresholds, and do not read the previous five entries as evidence that gait
structure was adequate.

**Lesson:** a threshold calibrated as "no worse than what we currently do" can
only ever certify the current behavior. Freeze thresholds against the mechanism
being sought — here, gait mechanics and demonstrated actuator capability — not
against the run in front of you. A gate that every candidate passes is not a
gate; it is a measurement you have stopped taking.

## 2026-07-26 — Measured Throughput And Budget Scale

**Question:** are the experiment budgets used above large enough to distinguish
candidates from seed noise?

**Observed result:** the real training pipeline sustains **5,970 fps** on this
machine (60k steps in 10 s, `walker_low_velocity_candidate`, 24 envs). The
50k rejection screens therefore cost about **8 seconds**, and a three-seed 150k
matrix costs about **75 seconds**. A 10M-step run costs 28 minutes; 50M costs
2.3 hours.

**What this implies:** the ledger's conclusion that four gait variants were
"too small for selection" (1.72–1.86 m) is the expected outcome of comparing
policies at well under 1% of the budget a 3D biped needs. The rejection-screen
method is sound; it has been spent adjudicating noise.

**Decision:** re-baseline at 5–10M steps per seed before running further
variant comparisons. This is a measurement, not yet a successful change.

## 2026-07-27 — Three-Seed 10M Natural-Velocity Re-Baseline

**Question:** does the combined rebalanced, reopened-exploration configuration
learn stable walking at the dynamically natural 1.0 m/s target?

**Protocol:** seeds 21–23 each resumed their matched `velocity_sigma_010`
checkpoint for 10M continuation steps. The fixed configuration used 0.5 action
scale, `gamma: 0.995`, `log_std_init: -1.0`, `ent_coef: 1e-3`, low survival/fall
economics, and a 0.15→1.0 m/s ramp over 3M steps. Final models were evaluated
for 20 deterministic and 20 stochastic episodes at 1.0 m/s.

**Observed result:** deterministic displacement was 9.78, 11.26, and 9.02 m
for seeds 21–23; peak torso height never exceeded 0.71 m. Stochastic
displacement was 9.86, 10.37, and 5.67 m, respectively. The mechanism is not
yet robust: stochastic fall rates were 30%, 25%, and 60%, while stance slip was
0.48, 0.57, and 0.41 m/s. Stride length increased to 5.7–9.0 cm but remains
below the 10 cm gate.

**Decision:** retain the natural-speed direction but do not promote it. Next,
isolate slip/recovery mechanisms with a fixed baseline: (1) measure per-foot
slip, touchdown speed, and fall lead-up from renders/telemetry; (2) screen only
one conservative slip-control intervention at a time for 1M on seed 21; (3)
advance only candidates meeting ≤30% falls and ≤0.18 m/s slip to seeds 21–23 ×
3M; and (4) require all existing gait floors before transfer testing. Artifacts:
`outputs/walker_low_velocity_candidate/seed_{21,22,23}/scale_evaluation_1ms.json`.

## 2026-07-27 — Slip And Recovery Mechanism Evaluation

**Question:** are high-speed falls primarily touchdown overshoot, late-stance
push-off, or recovery failure, and can a bounded stance-slip cost fix the
measured mechanism without sacrificing 1.0 m/s locomotion?

**Source and constants:** the final seeds 21–23 10M natural-velocity
checkpoints. Phase 0 used five stochastic rollouts per seed with no training
changes. Phase 1 resumed the seed-21 checkpoint for a fixed 1M continuation,
kept the 1.0 m/s target, reward economics, action scale, gamma, and exploration
fixed, and compared only slip weights 0.25 and 0.5. Each final policy received
20 deterministic, 20 stochastic, and five rendered stochastic episodes.

**Mechanism measurement:** the 0.5 s before each fall retained per-foot
tangential velocity at touchdown and mid-stance, normal force, slip direction,
torso roll/pitch, action delta, and target/achieved velocity. Across 7,144
contact samples and 2,839 touchdowns, pooled p90 slip was 1.3398 m/s and
touchdown-force p90 was 1,452.4 N. Five of six falls were classified as recovery
failure and one as touchdown overshoot; none was late-stance push-off.

**Observed result:**

| Variant | Det. falls / slip | Stoch. falls / slip | Stoch. displacement | Cadence / stride |
|---|---:|---:|---:|---:|
| control | 15% / 0.487 m/s | 20% / 0.500 m/s | 11.20 m | 19.24 / 7.47 cm |
| slip 0.25 | 15% / 0.278 m/s | 15% / 0.348 m/s | 11.28 m | 21.47 / 6.91 cm |
| slip 0.5 | 5% / 0.182 m/s | 25% / 0.290 m/s | 10.85 m | 23.05 / 6.73 cm |

**Visual check:** all 15 Phase-1 renders retained rapid, short-stride foot
contacts. They showed no launch, but confirmed the same contact-chatter/shuffle
pathology and included six sampled falls. Paths:
`outputs/quality_studies_walker_slip_recovery_20260727/videos/phase1`.

**What worked:** both slip weights materially reduced measured slip without
destroying displacement or height safety. The bounded reward used the
measurement-derived p90 rather than an invented clip.

**What failed:** neither candidate reached the frozen stochastic 0.18 m/s slip
gate. The larger weight lowered deterministic slip to 0.182 m/s but did not
transfer that control to stochastic actions, and both weights increased contact
cadence while shortening stride.

**Decision:** reject both candidates. Touchdown overshoot was not dominant, so
do not run PD damping. No candidate held the slip gate, so do not run increased
reset noise, three-seed confirmation, or transfer. The next proposal must
address recovery state sensitivity and the short-stride/contact-chatter
mechanism without loosening the gates. Artifacts:
`outputs/quality_studies_walker_slip_recovery_20260727`.

## 2026-07-26 — Reward Economics And Natural-Velocity Ramp

**Question:** can reducing survival/fall distortion and ramping from 0.15 to
1.0 m/s over 3M continuation steps produce useful walking?

**Source and change:** seed 21 resumed the 150k `velocity_sigma_010`
checkpoint. Both arms used `alive_bonus: 0.125`, `fall_penalty: 2.0`, and slip
weight 0.5; the control retained 0.15 m/s, while the candidate used the fixed
three-million-step `VelocityTargetRampCallback`.

**Observed result:** across 20 stochastic episodes, the control achieved 800
mean steps, no falls, 1.97 m displacement, and 0.056 m/s stance slip. The ramp
achieved 7.70 m displacement, but only 594 mean steps, a 40% fall rate, and
0.317 m/s stance slip. Peak height remained safe at 0.689 m.

**Decision:** reject the candidate despite its +5.73 m displacement gain: it
fails the frozen 30% fall and 0.18 m/s slip limits. Artifacts:
`outputs/quality_studies_walker_velocity_ramp_3m_20260726`.

## 2026-07-27 — Action-Memory Evaluation Implementation

**Question:** can short-term action context make the stochastic policy less
state-sensitive during recovery and replace rapid contact chatter with longer
swings and strides?

**Source and change:** the previous 35-D checkpoints cannot be resumed after an
observation-shape change. The new `walker-action-memory` study therefore trains
matched seed-21 lineages from scratch: a 35-D coordinate-free v2 control and a
45-D candidate that appends the command actually applied to PD control on the
preceding step.

**Constants:** both arms retain the 0.15→1.0 m/s ramp, PPO settings, physics,
randomization, bounded 0.5 stance-slip intervention with its measured 1.3398
m/s clip, and every frozen fall/slip/displacement/height and real-gait gate.
There is no new reward term.

**Budget and decision rule:** the screen requires 10M steps per arm, 20
deterministic and stochastic episodes, and five stochastic renders. The
candidate advances only if every metrics gate passes and the renders receive
explicit approval. Confirmation trains seeds 22–23 at 10M; transfer remains
conditional on all three seeds.

**Implementation validation:** a 2,400-step smoke completed both observation
shapes, training, evaluation, fall telemetry, GIF rendering, report writing,
and the non-advancement path. Both sampled stochastic episodes fell and neither
arm met locomotion gates, which is expected at 0.024% of the evidence budget.

**Decision:** the workflow is ready, but no learning claim or candidate
selection follows from the smoke. Run the full seed-21 screen before deciding
whether previous-action context addresses recovery or gait structure.
Artifacts:
`outputs/quality_studies_walker_action_memory_smoke_20260727`.

## How To Append A Future Entry

Do not rewrite an old failure to make a later result look inevitable. Add a
dated entry containing:

1. **Question:** the specific uncertainty being tested.
2. **Source:** exact checkpoint family, seeds, and prior stage.
3. **Change:** configuration differences from the control.
4. **Constants:** physics, gates, rollout schedule, and other held parameters.
5. **Budget:** smoke, rejection, multi-seed, and transfer budgets actually run.
6. **Observed result:** deterministic and stochastic metrics, per seed.
7. **Visual check:** what the policy physically did and the video path.
8. **What worked:** improvements directly supported by evidence.
9. **What failed:** gate failures, exploits, variance, or methodological flaws.
10. **Decision:** reject, repeat, advance, or promote, with the exact reason.
11. **Artifacts:** output directory, report, relevant config, and commit.

If a historical value is later found to be wrong, append a dated correction
instead of silently replacing the original interpretation. Keep observation
separate from inference, and label proposed work as a hypothesis until it has
run.

## 2026-07-27 — Reward Structure: The Gate Measures Gait, The Reward Never Paid For It

**Question:** the preceding eight entries all shaped displacement, slip, or
touchdown proxies and all failed to lengthen the stride. Is the stride collapse
caused by the reward being *indifferent* to gait structure rather than by
insufficient budget, actuator authority, or exploration?

**Diagnostic measurements (before any training):**

Three candidate explanations were tested and *rejected*:

1. *No lateral degree of freedom.* All ten joints rotate about Y
   (`linkJointAxis=[[0,1,0]]*10`), and in single support the COM sits 35 mm
   outside the stance-foot support polygon. But sampling 300 actions in single
   support, 60% produced a **restoring** roll change with up to 8 rad/s of
   authority against 1.1 rad/s of accumulated drift. Lateral stabilisation is
   momentum- and contact-mediated, not impossible.
2. *PD gains suppress stride-scale motion.* With the torso pinned, the shipped
   `position_gain: 0.1 / velocity_gain: 1.0` tracks a 1 Hz hip swing at **0.97**
   achieved/commanded amplitude. Combined with the open-loop 33.7 mm clearance
   already recorded above, actuation is not the constraint.
3. *Budget.* Rejected previously; 10M costs ~30 min at the measured 5,500 fps.

The reward decomposition at the measured operating point (v = 0.889 m/s, from
4,193 stochastic steps on the seed-21 10M checkpoint) is:

| term | value/step |
|---|---:|
| alive | +0.750 |
| velocity | +0.278 |
| stance_slip | −0.250 |
| orientation | −0.100 |
| action | −0.013 |
| gait_step_progress | +0.007 |

Survival is **2.7× the velocity term** and one fall costs **144 steps** of
velocity reward, so the optimal policy minimises single-support time while
drifting forward — which is the chatter. Three specific defects:

- **The Gaussian velocity reward has no gradient away from its target.** At
  `velocity_sigma: 0.10` with `target_velocity: 1.0` it pays 3.3e-4 at 0.6 m/s
  and 1.3e-14 at 0.2 m/s. Sigma was calibrated in the 0.15 m/s regime and
  `VelocityTargetRampCallback` rescales only the target, so for most of the 3M
  ramp the velocity signal is under 1% of the alive bonus.
- **`gait_step_progress` is a duplicate of the velocity reward.** It pays pelvis
  advance between alternating touchdowns, which telescopes to total displacement
  and is therefore cadence-invariant. It is structurally incapable of preferring
  a long stride to a short one at the same speed — which is why weight 40.0
  produced no measurable effect.
- **`torque_penalty_weight` charges action magnitude, not rate.** It taxes a
  held stride and leaves high-frequency chatter free.

Measured directly: **at the same forward speed the control reward prefers a
1 Hz walk to the measured chatter by only +0.20/step**, and that margin comes
entirely from the slip term — whose own measured effect is to *shorten* contact.

**Change (candidate only):** `alive_bonus` 0.75 → 0.10, `fall_penalty` 40 → 2,
`velocity_mode` gaussian → `clipped_linear`, `stance_slip_penalty_weight`
0.5 → 0, plus three terms weighted against the measured signals:
`action_rate_penalty_weight: 0.10` (‖a_t − a_t−1‖² averages 1.45),
`swing_clearance_weight: 8.0` at a 0.05 m target (mean lift was 5.2 mm), and
`touchdown_rate_penalty_weight: 1.0` above 2.5 Hz (measured cycle frequency was
9.8 Hz). Under the candidate reward the same walk-vs-chatter comparison is
**+0.729/step**.

**Constants:** identical physics, PPO settings, seed, budget, randomization, and
0.15→1.0 ramp in both arms. Both trained **from scratch** — every prior walking
policy was a continuation of a balance checkpoint trained with
`log_std_init: -1.5, ent_coef: 0.0` to stand still.

**Budget:** paired single-seed (21) screen, 10M steps per arm, 20 deterministic
and 20 stochastic evaluation episodes at target 1.0 m/s.

**Observed result (stochastic):**

| metric | control | candidate | delta |
|---|---:|---:|---:|
| episode steps | 763 | 800 | +37 |
| displacement | 12.33 m | 16.07 m | +3.74 m |
| fall rate | 5% | 0% | −5 pts |
| stride length | 0.117 m | 0.413 m | **×3.5** |
| foot clearance | 7.6 mm | 63.4 mm | **×8.3** |
| swing duration | 0.083 s | 0.263 s | ×3.2 |
| cadence /100 steps | 11.90 | 9.09 | −2.81 |
| stance slip | 0.223 m/s | 0.280 m/s | +0.057 |
| peak torso height | 0.701 m | 0.723 m | +0.022 |

Frozen `WALKER_GAIT_GATE`: control **8/12**, candidate **10/12**. The candidate
newly passes foot clearance (0.0634 ≥ 0.02) and progress per alternating
touchdown (0.2147 ≥ 0.05). Both still fail the cadence ceiling (9.09 > 8.5) and
the slip ceiling (0.280 > 0.18).

**Visual check:** `walker_reward_v2_{control,candidate}.gif` and
`gait_signature.png`. The control's contact trace is dense bilateral tapping at
~5 Hz with 25–60 mm foot excursions — the documented chatter. The candidate
shows clearly separated contact blocks with real swing arcs peaking at 137 mm.
Peak torso height 0.72 m rules out launching in both. **However**, over 300
steps the candidate runs 30.7% right-foot contact against 16.0% left, mean
stance 0.090 s right against 0.057 s left, **0.7% double support and 54%
flight**. That is an asymmetric bounding run, not a walk.

**What worked:** the reward diagnosis is supported. Removing the survival
distortion, giving the velocity term a gradient, and paying directly for the
gated quantities moved stride and clearance by 3.5× and 8.3× — the first
material movement in either quantity across nine entries — while eliminating
falls. Training from scratch also beat the continuation lineage on its own
terms: the from-scratch *control* reached 0.117 m stride and 7.6 mm clearance
against the resumed lineage's 0.075 m and 0.7 mm, supporting the hypothesis that
continuing from an exploration-collapsed stand-still checkpoint suppresses gait
discovery.

**What failed:** the candidate does not pass every frozen gate, so it is not
promotion-ready. Cadence remains above the 2.5 Hz band, and removing the slip
penalty raised stance slip as expected. More importantly the resulting gait is
an asymmetric run: the reward now pays for clearance, stride, and cadence but
still contains **no term that prefers a walk to a run** — nothing rewards double
support or penalises flight, and nothing penalises left/right asymmetry.

**Decision:** do not promote, and do not run seeds 22–23, the 3M extension, or
transfer. Keep the reward changes as the new baseline for the next isolated
screen. The next change should add a double-support/flight term and a gait
symmetry term, and should be screened against this candidate as the paired
control. `max_stance_slip_speed: 0.18` still needs recalibration from a faster
reference gait before it gates anything at 1.2 m/s — the source comment already
says so, and this result does not license raising it.

**Lesson:** a reward that is *indifferent* between two behaviours cannot be
fixed by shaping a proxy for the one you want. Before adding another shaping
term, measure whether the reward already distinguishes the target behaviour from
the pathology at equal task performance. Here it differed by +0.20/step across
nine experiments' worth of tuning.

**Artifacts:** `outputs/quality_studies_walker_reward_v2_20260727/`,
configs `walker_reward_v2_control.yaml` and `walker_reward_v2_candidate.yaml`,
commit `cb2b4bc`.

## 2026-07-28 — Walk-vs-Run Screen: Symmetry Solved, Double Support Did Not Appear

**Question:** the reward_v2 candidate reached 0.41 m strides and 63 mm clearance
by *running* — 0.7% double support, 54% flight, 30.7% right-foot contact against
16.0% left. Do a flight penalty and a gait-symmetry penalty convert that into a
walk?

**Source:** `walker_reward_v2_candidate` seed-21 10M checkpoint serves as the
paired control directly; it is already a from-scratch run under identical
settings, so only the new arm was trained.

**Change:** two terms, and nothing else. `flight_penalty_weight: 0.5` charged per
step with neither foot supported; `gait_symmetry_penalty_weight: 0.5` charged in
proportion to the running left/right stance duty imbalance. Weights sized against
the measured control (0.54 flight fraction, 0.315 duty imbalance) so each lands
near 0.2–0.3/step against a ~1.0/step velocity term.

**Constants:** identical physics, PPO settings, seed 21, 10M budget,
randomization, 0.15→1.0 ramp, and every other reward weight.

**Pre-registered prediction:** measured against the control's own behaviour, the
v2 reward preferred a symmetric 1.2 Hz walk to the bounding run by only
+0.041/step — near-indifference. Under v3 the same comparison is +0.458/step.

**Observed result (stochastic, 20 episodes):**

| metric | v2 (ran) | v3 | |
|---|---:|---:|---|
| duty imbalance | 0.291 | **0.014** | symmetry solved |
| flight fraction | 57.6% | **29.0%** | halved |
| foot clearance | 63.4 mm | 81.8 mm | improved |
| **double support** | 0.1% | **0.4%** | **unchanged** |
| stance slip | 0.280 m/s | **0.880 m/s** | 3.1× worse |
| stride | 0.413 m | 0.252 m | worse |
| displacement | 16.07 m | 13.12 m | worse |
| fall rate | 0% | 5% | worse |

Frozen `WALKER_GAIT_GATE`: **10/12 for both arms** — no net gate movement. v3
newly passes nothing; it improves flight (0.29 vs 0.58, both already passing) and
still fails the cadence ceiling (9.58 > 8.5) and slip ceiling (0.880 > 0.18).

**Visual check:** `v3_surviving.png`, `v3_surviving.gif`. The first sampled
rollout fell at 71 steps and was discarded as unrepresentative; the second ran
799 steps at 1.03 m/s. It shows clean, near-perfectly alternating contacts
(imbalance 0.014) with 150–200 mm foot peaks — a genuine symmetric jog. But the
contact trace never overlaps: the robot is always either on one foot or
airborne.

**What worked:** the symmetry term is an unambiguous success and should be
retained — duty imbalance fell from 0.291 to 0.014, and the asymmetric limp
visible in the v2 renders is gone. The flight penalty also did what it was
weighted to do, halving flight fraction.

**What failed:** the screen did not produce a walk, and it cost displacement,
stride, and fall rate to get there. The mechanism is now clear and was a design
error on my part: **penalising flight is not the same as rewarding double
support.** Forced to keep a foot down, the policy satisfied the constraint by
extending *single* support (42.3% → 70.6%) rather than by overlapping the feet,
so double support stayed at ~0. Extending single-support contact at 1 m/s with
no slip penalty — removed in v2 because it was manufacturing chatter — is also
exactly what produced the 3.1× slip regression.

A second, procedural flaw: this screen changed **two** terms at once, violating
the one-causal-factor rule. Their effects happened to be separable in telemetry
(imbalance attributes to symmetry, flight fraction and slip to the flight
penalty), so the conclusions stand, but the separation was luck rather than
design.

**Decision:** reject v3 as a promotion candidate; do not run seeds 22–23 or
transfer. **Retain the symmetry term** — it is independently supported and cost
nothing attributable. **Drop or reduce the flight penalty** in favour of a direct
double-support reward, which is the term that actually encodes the target
behaviour. Reinstate a clipped stance-slip penalty at the same time: the chatter
mechanism that made it counterproductive in the v1 studies is now blocked by
`touchdown_rate_penalty_weight`, so its old failure mode no longer applies.

**Lesson:** a penalty on the complement of a behaviour is not a reward for that
behaviour when a third option exists. Flight, single support, and double support
are three states, not two; charging one of them let the policy escape into the
second rather than the intended third. Before pricing a behaviour by penalising
its opposite, enumerate every state the agent can occupy.

**Artifacts:** `outputs/quality_studies_walker_reward_v3_20260728/`,
config `walker_reward_v3_candidate.yaml`, commit `f51d15b`.

## 2026-07-28 — Double Support Screen: Best Gate Score Yet, And A Farmable Clearance Reward

**Question:** does pricing double support directly — rather than penalising its
complement — produce the double-support phase the v3 screen failed to create,
and does reinstating a clipped slip penalty control the slip regression?

**Source:** `walker_reward_v3_candidate` seed-21 10M checkpoint as paired
control. Only the new arm was trained.

**Change:** two coupled additions and nothing else.
`double_support_reward_weight: 0.5` and `stance_slip_penalty_weight: 0.35` with
`stance_slip_penalty_clip: 1.5`. The flight penalty was retained at 0.5 — it did
halve flight, and its failure was the missing double-support term.

**Calibration:** both weights were measured, not guessed. The double-support
weight is bounded above by a standing exploit (standing scores 100% double
support): a 1 m/s walk beats standing by +0.757/step at weight 0.5, +0.007 at
1.5, and **loses by −0.368 at 2.0**. That bound is now a test. The slip clip is
deliberately **not** the p90: v3 slip is heavy-tailed (p50 0.219, p75 0.565,
p90 3.60, max 7.47), so a p90 clip would hand the gradient to touchdown-impulse
spikes. 1.5 sits above the bulk and below the spikes.

**Observed result (stochastic, 20 episodes):**

| metric | v3 | v4 | |
|---|---:|---:|---|
| **double support** | 0.4% | **5.2%** | first movement in this quantity |
| **cadence /100** | 9.58 | **7.30** | **now inside the 1.5–8.5 band** |
| **stance slip** | 0.880 m/s | **0.287 m/s** | 3.1× better, still fails 0.18 |
| displacement | 13.12 m | 13.50 m | + |
| flight | 29.0% | 36.4% | worse |
| foot clearance | 81.8 mm | 41.5 mm | worse |
| stride | 0.252 m | 0.218 m | worse |
| duty imbalance | 0.014 | ~0.30 | **regressed** |

Frozen `WALKER_GAIT_GATE`: **11/12 — the best score any arm has reached.** The
cadence ceiling passes for the first time. The only remaining failure is
`stance_slip <= 0.18` at 0.287.

**Visual check:** `v4_surviving.png`, `v4_surviving.gif`, 799 steps at 1.06 m/s.
The robot **hops on its right leg while the left leg does all the swinging** —
right foot peaks at 50–80 mm with visible contact chatter, left foot swings
150–270 mm. Right foot is in contact 47.2% against the left's 23.7%.

**Root cause of the asymmetry — a defect in the v2 reward implementation.** The
env feeds `swing_clearance` from `GaitStep.swing_clearance_now`, which is the
**max over currently-swinging feet**. One high-swinging leg therefore collects
full clearance credit while the other drags. The telemetry proves the farm:

| | v3 | v4 |
|---|---:|---:|
| `reward_swing_clearance_mean` (earned) | 0.360 | 0.257 (−29%) |
| `gait_foot_clearance_mean` (measured, gated) | 0.0818 | 0.0415 (−49%) |

The policy retained 71% of the reward while real per-foot clearance halved, and
it is *paying* a 4.8× larger symmetry penalty (−0.028 → −0.133) to do so because
the farm is worth more than the penalty. The gate telemetry is honest — it
averages per-touchdown clearances per foot — so only the reward term was wrong.
This defect was latent in v2 and v3; it only became profitable once symmetry and
double-support pressure made single-leg specialisation attractive.

**What worked:** pricing the target state directly moved it. Double support went
0.4% → 5.2% where the flight penalty alone had moved it 0.1% → 0.4%. The
reinstated slip penalty cut slip 3.1× without reproducing the chatter it caused
in the v1 studies, confirming that `touchdown_rate_penalty_weight` closes that
escape route. Cadence entered the frozen band.

**What failed:** 5.2% double support is still far from the ~25% of a walk, and
the arm regressed clearance, stride, flight, and symmetry. It is not
promotion-ready at 11/12.

**Change made in response:** added `touchdown_clearance_weight`, which pays
per-foot on the step a foot lands, proportional to the clearance that foot
actually achieved — the same quantity `gait_foot_clearance` gates on, so it
cannot be farmed by one leg. `swing_clearance_weight` is retained at zero
default with a warning so v2–v4 stay reproducible.

**Decision:** reject v4 as a promotion candidate; do not run seeds 22–23 or
transfer. Do **not** run another reward screen until the clearance term is
switched to the per-foot form — every clearance result from v2 onward was
measured against a farmable signal. The next screen should be v4 with
`swing_clearance_weight: 0` and `touchdown_clearance_weight` sized to match the
dense term's expected value, and should re-check whether the symmetry regression
disappears once the farm is closed.

**Lesson:** when a reward aggregates over interchangeable body parts, check
whether the aggregation is farmable by specialising one of them. `max` over feet
rewards having *a* good leg; the gate measures *both* legs. Whenever a reward
term and its gate compute the same-sounding quantity differently, the policy will
find the gap — here it was worth more than the penalty explicitly designed to
prevent it.

**Artifacts:** `outputs/quality_studies_walker_reward_v4_20260728/`,
config `walker_reward_v4_candidate.yaml`, commit `0b4442f`.

## 2026-07-28 — Clearance-Farm Screen: Hypothesis Confirmed, And The Fourth Hack

**Question:** the v4 arm hopped on one leg because `swing_clearance` is the max
over swinging feet, letting one high leg collect full credit. Does closing that
farm restore the symmetry v3 had achieved?

**Source:** `walker_reward_v4_candidate` seed-21 10M checkpoint as paired
control. Only the new arm was trained.

**Change:** exactly one. `swing_clearance_weight` 8.0 -> 0 and
`bilateral_clearance_weight` 0 -> 8.0, same 0.05 m target. The bilateral term
pays the LOWER of the two feet's most recent swing clearances, densely, with a
stale value counted as zero. It was chosen over the per-touchdown form added in
`db2d21f` because that form scales with touchdown COUNT and would fight the
cadence ceiling v4 had just brought inside its band.

**Observed result (stochastic, 20 episodes):**

| metric | v4 | v5 | |
|---|---:|---:|---|
| stance duty imbalance | 0.303 | **0.015** | hypothesis confirmed |
| **double support** | 5.2% | **31.4%** | into the walk range |
| single support | 58.5% | **13.9%** | collapsed |
| flight | 36.4% | 54.7% | worse |
| cadence /100 | 7.30 | 4.20 | still in band |
| progress/touchdown | 0.1049 | 0.0463 | now FAILS |
| fall rate | 5% | 15% | worse |
| episode length | 763 | 688 | worse |
| mid-stance slip | 0.184 | 0.244 | worse |

Frozen `WALKER_GAIT_GATE`: **10/12**, down from v4's 11/12. Newly failing:
progress per alternating touchdown.

**Visual check:** `v5_surviving.png`, `v5_surviving.gif`, 799 steps at 1.16 m/s.
The two foot-height traces are **nearly superimposed** and the contact bands are
aligned: both feet lift together to ~90-100 mm, land together, and leave
together. The robot is **bunny-hopping on both legs**.

**What worked:** the clearance farm was indeed the cause of v4's asymmetry.
Closing it restored symmetry outright — stance duty imbalance 0.303 -> 0.015 —
**without touching `gait_symmetry_penalty_weight`**. That was the pre-registered
prediction and it held. Double support also finally reached the walk range.

**What failed:** the gait is not a walk. Double support 31.4% plus flight 54.7%
leaves only 13.9% single support, against roughly 75% for a real walk. Every
term is satisfied by hopping: two feet moving in phase are perfectly symmetric,
land together (double support), lift together (bilateral clearance), and do so
within the cadence band.

**The pattern across four screens.** Each added property term has been satisfied
by a new non-walking gait:

| screen | added | resulting gait |
|---|---|---|
| v2 | clearance, stride, action-rate, cadence | asymmetric bound |
| v3 | flight penalty, symmetry | symmetric jog |
| v4 | double support, slip | one-legged hop |
| v5 | bilateral clearance | two-footed bunny hop |

The reward now specifies the *marginal properties* of a walk — clearance,
cadence, symmetry, support-state fractions — but never the one thing that
defines it: **the legs must be in anti-phase.** Symmetry is satisfied by
in-phase motion just as well as by alternation, because equal duty says nothing
about ordering. No per-step marginal can express a phase relationship, which is
why each new term has been absorbed rather than resisted.

**Decision:** reject v5 as a promotion candidate. Retain the bilateral clearance
term — it fixed the farm and restored symmetry, both confirmed. Do **not** add a
fifth marginal property term. The next change should encode the gait *cycle*
directly: a phase clock in the observation plus a reward on matching a periodic
reference contact schedule (the standard approach in the sim-to-real bipedal
literature), which forces the R -> RL -> L -> LR ordering that marginals cannot.
This is also the observation work deferred on 2026-07-27; it is
checkpoint-incompatible and should be bundled with the torso-frame velocity and
heading fixes so the obs change is paid for once.

**Note on the slip gate.** v4 remains the best arm at 11/12 and its only failure
was `stance_slip <= 0.18` at 0.287 — which the new `gait_mid_stance_slip_speed`
telemetry shows is dominated by landing impact, not sliding (0.153 mid-stance,
under the ceiling). Whether the gate should measure mid-stance or whole-stance
slip is an open decision that must be made on mechanism, not on v4's numbers.
No threshold has been changed.

**Lesson:** properties are not structure. A set of per-step marginal constraints
can be jointly satisfied by a behaviour that violates the relationship between
them — here, four independent gait properties were all satisfied by hopping.
When the target behaviour is defined by a temporal relationship between parts,
reward the relationship, not a checklist of its symptoms.

**Artifacts:** `outputs/quality_studies_walker_reward_v5_20260728/`,
config `walker_reward_v5_candidate.yaml`, commit `7c9eb68`.

## 2026-07-28 — Gait Phase Screen: Anti-Phase Achieved, Schedule Kinematically Unreachable

**Question:** four screens of per-step property terms were each absorbed by a
non-walking gait, ending with v5 hopping on both legs in phase. Does a
phase-indexed reference contact schedule produce anti-phase alternation?

**Source:** `walker_reward_v5_candidate` seed-21 10M checkpoint as paired
control. Both arms trained from scratch (v6's observation is 37-D, not 35-D).

**Change:** `observation.include_gait_phase` appends (sin, cos) of a gait clock;
`phase_contact_weight: 1.0` pays the fraction of feet matching the schedule
(right leg in stance over phase [0, 0.6), left the same window half a cycle
later). `double_support_reward_weight` 0.5 -> 0, since it is subsumed and in
exact conflict: standing on both feet during a single-support window trades 0.5
of phase match for 0.5 of bonus, leaving double-support timing unconstrained.

**Observed result (stochastic, 20 episodes):**

| metric | v5 | v6 | |
|---|---:|---:|---|
| **single support** | 13.9% | **62.1%** | the target |
| right-only / left-only | 7.5 / 6.4% | **30.0 / 32.1%** | balanced |
| double support | 31.4% | 3.5% | |
| flight | 54.7% | 34.4% | |
| phase match reward | 0.000 | 0.616 | of a possible 1.0 |
| displacement | 13.32 m | 14.92 m | + |
| episode length | 688 | 782 | + |
| fall rate | 15% | 10% | + |
| cadence /100 | 4.20 | 9.82 | now FAILS the 8.5 ceiling |
| foot clearance | 33.4 mm | 16.4 mm | now FAILS the 20 mm floor |

Frozen `WALKER_GAIT_GATE`: **9/12**, down from v5's 10/12 and v4's 11/12.

**Visual check:** `v6_surviving.png`, `v6_surviving.gif`, 799 steps at 1.17 m/s.
The two foot-height traces are **no longer superimposed** — they alternate. The
bunny hop is gone and duty imbalance is 0.059. Contact bursts are irregular
rather than a clean rhythm.

**What worked:** the phase clock did exactly what the four preceding marginal
terms could not. Single support went 13.9% -> 62.1% with the two legs
near-perfectly balanced, and anti-phase alternation appeared for the first time
in this ledger. Displacement, episode length and fall rate all improved.

**What failed — a specification conflict I introduced.** The schedule period and
the velocity target are mutually unreachable on this morphology:

| quantity | value |
|---|---:|
| leg length, hip to ankle | 0.480 m |
| hip excursion at `action_scale: 0.5` | ±0.600 rad |
| kinematic step ceiling, `2 L sin(theta)` | 0.542 m |
| kinematic stride ceiling | 1.084 m |
| **top speed at a 1 Hz cycle** | **1.08 m/s** |
| **speed the policy actually runs** | **1.14 m/s** |

A 1 Hz cycle at 1.14 m/s demands a 1.14 m stride, which exceeds the ceiling even
at full hip excursion. The policy cannot satisfy both, and the velocity term
(1.0/step) outweighs the phase term, so it kept the speed and took partial phase
credit (0.616). Stepping at 2.95 Hz against a 1 Hz clock leaves roughly 0.17 s
per swing, which is why clearance halved to 16.4 mm and failed its gate; the
achieved 0.21 m stride accounts for only part of the distance, with stance slip
at 0.347 m/s making up the rest. The policy uses 77% of the available hip range,
so this is a schedule/target inconsistency, not an actuation limit.

**Decision:** retain the phase clock and schedule — the mechanism is validated.
Reject v6's *parameters*. The next screen changes one number:
`gait.cycle_period_s` 1.0 -> 0.55, which at the 1.0 m/s target demands a 0.55 m
stride, 51% of the kinematic ceiling, and implies 6.06 alternating touchdowns per
100 steps, inside the frozen 1.5-8.5 band. Nothing else changes.

**Lesson:** a reference schedule is a kinematic claim, not just a reward shape.
`v = stride x cycle_frequency` ties the period to the velocity target and the
leg geometry; choosing a period without checking that product asks the policy to
satisfy two constraints that cannot both hold, and it will drop the cheaper one.
Check the arithmetic of a reference trajectory against the morphology before
training against it.

**Artifacts:** `outputs/quality_studies_walker_reward_v6_20260728/`,
config `walker_reward_v6_candidate.yaml`.

## 2026-07-28 — Correction: Swing Segmentation Was Not Debounced

A dated correction to every clearance, swing-duration and stride figure recorded
above, filed under the rule that a wrong historical value is corrected by
appending. No earlier observation is retracted; the measurements were real, the
instrument was not.

**What was wrong.** `WalkerGaitTracker` debounced *touchdowns*
(`step - _last_touchdown_steps[side] >= touchdown_debounce_steps`) but reset a
swing's reference height on **any** raw contact break. The same contact stream
was therefore filtered two different ways, and a single swing interrupted by a
momentary re-contact was recorded as several small swings.

**Evidence.** On the reward_v7 checkpoint, re-deriving clearance while merging
contact gaps shorter than N steps:

| merge gaps <= | swings counted | mean clearance |
|---:|---:|---:|
| 0 (what the tracker did) | 150 | 7.2 mm |
| 3 | 85 | 14.2 mm |
| 5 | 45 | 20.8 mm |

Cadence independently implied ~45 swings (5.90 alternating touchdowns per 100
steps over 762 steps), so the raw signal over-counted by 3.2x. Raw foot-height
range over the same episode was 60 mm against a reported 7.2 mm clearance.

**Why it mattered beyond the metric.** `bilateral_clearance_weight` is fed from
this signal, and on v7 it earned **0.003 of a possible 0.400** — 27% of the
reward left untaken with no gradient to climb, because the quantity it paid for
was being measured as noise.

**Change.** Event segmentation (swings, stances, touchdowns) now runs on a
debounced contact signal; a swing is dated from the *raw* break so the
confirmation lag does not eat the early part of the lift; slip and the
support-occupancy fractions stay on the raw signal, being instantaneous
measures rather than events.

**Corrected re-evaluation, all six arms, 20 stochastic episodes:**

| | v2 | v3 | v4 | v5 | v6 | v7 |
|---|---:|---:|---:|---:|---:|---:|
| stride (m) | 0.460 | 0.334 | 0.295 | 0.235 | 0.342 | **0.527** |
| clearance (m) | 0.069 | **0.107** | 0.055 | 0.038 | 0.021 | 0.018 |
| single support | 42.3% | 70.6% | 58.5% | 13.9% | 62.1% | **74.9%** |
| flight | 57.6% | 29.0% | 36.4% | 54.7% | 34.4% | **20.7%** |
| stance slip | 0.280 | 0.880 | 0.287 | 0.340 | 0.347 | **0.218** |
| mid-stance slip | 0.319 | 0.196 | 0.208 | 0.251 | 0.249 | **0.188** |
| phase match | — | — | — | — | 0.616 | **0.802** |
| **gates** | 11/12 | 10/12 | 10/12 | 11/12 | **11/12** | 10/12 |

The ranking moves: v4 drops 11/12 -> 10/12 (cadence 8.56 now exceeds the 8.5
ceiling) and v6 rises 9/12 -> 11/12 (clearance and cadence both pass). Clearance
was never as catastrophic as the broken instrument suggested — it was 38-107 mm
in v2-v5, not 7-33 mm — so the "clearance collapsed" reading in the v6 and v7
entries above overstated a real but smaller decline.

**What the corrected data says.** v7 is structurally the closest to a walk this
project has produced: 74.9% single support, 20.7% flight, 0.527 m stride at
1.77 Hz, legs balanced, contact phase-locked at 0.802. Its two remaining gate
failures are narrow — clearance 0.0176 against 0.020, and stance slip 0.218
against 0.180 (mid-stance 0.188, essentially at the line).

**On the slip gate.** `stance_slip <= 0.18` now fails in **all six arms**, best
0.218, across gaits ranging from a bound to a hop to a phase-locked walk. A
threshold measured in the 0.1 m/s regime that no gait at ~1.1 m/s has come
within 20% of is more likely mis-scaled than universally violated. It still has
not been changed, and should not be changed to make a candidate pass; it needs
recalibration from a reference gait measured at the target speed, as the source
comment on `WALKER_GAIT_GATE` already requires.

**Lesson.** When two metrics derived from the same signal disagree by a constant
factor, suspect the derivation before the behaviour. Cadence said 45 swings and
clearance said 150; that ratio was visible in the data for five entries before
anyone divided one by the other. A reward term reading near-zero while its
theoretical maximum is 27% of total reward is the same signal in a different
form — an untaken gradient that large is usually a broken measurement, not a
stubborn policy.

**Artifacts:** `outputs/quality_studies_walker_recheck_20260728/`.

## 2026-07-28 — Correction: Stance Slip Measured The Link Origin, Not The Contact

A second dated correction to the instrument, filed like the one above.
`stance_slip <= 0.18 m/s` had failed in all six arms; this explains part of why,
and — more importantly — shows why relaxing it would be the wrong move.

**What was wrong.** `_foot_slip_speeds` returns the velocity of the foot **link
origin**. A foot rotating about a stationary contact edge — ordinary heel-off
and toe-off — moves its origin while nothing slides. Slip proper is the velocity
of the material point at the contact:

    v_contact = v_com + omega x (r_contact - r_com)

**Measured across all six checkpoints (20 stochastic episodes each):**

| | v2 | v3 | v4 | v5 | v6 | v7 |
|---|---:|---:|---:|---:|---:|---:|
| link origin (gated) | 0.280 | 0.880 | 0.287 | 0.340 | 0.347 | 0.218 |
| **contact point (true slip)** | **0.128** | **0.713** | 0.190 | 0.206 | 0.227 | **0.163** |
| rotation share | 55% | 18% | 37% | 39% | 37% | 34% |

Rotation accounts for 18-55% of the gated value, and the share grows with how
much the foot pivots. v7's median contact-point slip is 0.010 m/s — the foot is
planted to within a centimetre per second half the time.

**Validity check.** A slip metric that merely flatters candidates would be
useless. This one still separates v3 — the arm rendering showed visibly skidding
— at 0.713, three to six times every other arm. It discriminates.

**Caveat on the estimator.** The value taken is the *slowest* contact point, on
the argument that it is the one anchoring the foot. That is the generous choice;
a mean over contact points would read higher. The v3 separation holds either way.

**Why this does NOT license relaxing the gate.** Under contact-point slip, v2
passes stance slip — and stance slip was its *only* failure, so **v2 would score
12/12**. v2 is the asymmetric bound: 57.6% flight, 0.1% double support, right
foot in contact 27.3% against the left's 15.0%, and its render shows a bounding
run. A gate set that awards a perfect score to that is not measuring walking.
The frozen set has no double-support floor and a 60% flight ceiling, neither of
which a bound violates.

**Decision:** `gait_contact_point_slip_speed` is added as **telemetry only**.
`max_stance_slip_speed` is unchanged, still 0.18, and still evaluated on the
link-origin metric. Switching the gate to the physically correct quantity is
justified on its own terms, but doing it in isolation would certify a bound as a
walk, so it must be paired with a double-support floor and a tighter flight
ceiling. That is a gate-design decision, not a measurement one, and it is left
open rather than made with candidates in view.

**Lesson.** Fixing a measurement can be correct and still be the wrong thing to
act on alone. The right instrument revealed that the *gate set*, not the
threshold, was the weaker link: v2 was one metric definition away from a perfect
score on a gait nobody would call walking. When correcting an instrument moves a
candidate across a line, check what else is now on the passing side.

**Artifacts:** `outputs/quality_studies_walker_recheck_20260728/`.

## 2026-07-29 — Gait Gate V2 Frozen Before The Corrected V7 Rerun

**Question:** how can the gate use the physically correct contact-point slip
metric without certifying the v2 bound as a walk?

**Calibration rule:** support thresholds are derived from gait semantics and
the configured reference schedule, not from the six candidate measurements.
For an anti-phase schedule with `stance_duty: 0.6`, each foot is planted for
60% of a cycle, which implies 20% nominal double support and zero flight. Gate
v2 retains half that nominal overlap as its floor and permits an equal
raw-contact tolerance in the opposite direction:

- double support at least 10%;
- flight at most 10%.

The slip metric switches from foot-link-origin speed to
`gait_contact_point_slip_speed_mean`, the planar velocity of the slowest
material contact point. The numeric ceiling remains 0.18 m/s; correcting the
instrument is not used as a reason to loosen it. Cadence, progress, stride,
clearance, survival, fall, displacement, height, and same-foot-sequence limits
are unchanged.

**Freeze:** `WALKER_GAIT_GATE["gate_version"] == 2` and regression tests pin
the metric and all three thresholds. The gate was committed before producing a
new v7 training result. The next experiment is a from-scratch seed-21 rerun of
the otherwise unchanged v7 policy. Unlike the previous checkpoint, it will
train against the corrected debounced bilateral-clearance signal. Seeds 22–23
remain blocked unless seed 21 passes every v2 criterion and visual review.

## 2026-07-29 — Corrected V7 Rerun: Clearance Fixed, Support Gate Fails

**Question:** with the bilateral-clearance reward finally receiving correctly
debounced swing events, does an otherwise identical v7 run clear the gait gate?

**Constants:** seed 21, 10M PPO steps from scratch, 0.15→1.0 m/s velocity ramp,
0.55 s gait period, 0.6 stance duty, all reward weights, physics,
randomization, and optimizer settings. The only YAML difference is
`experiment_name`, so the original checkpoint is preserved. Gate v2 was
already committed as `ccce8fc`.

**Result:** training completed at 10,002,432 steps. The corrected reward was no
longer starved: its stochastic contribution increased from 0.100 to 0.218 per
step. Twenty deterministic and stochastic episodes then completed with no
falls.

| stochastic metric | original v7 | corrected rerun | gate |
|---|---:|---:|---:|
| episode steps | 762.25 | **800.00** | ≥600 |
| displacement | 13.72 m | **13.87 m** | ≥5 m |
| contact-point slip | 0.163 m/s | **0.124 m/s** | ≤0.18 m/s |
| cadence / 100 steps | 5.90 | **5.99** | 1.5–8.5 |
| progress / touchdown | 0.273 m | **0.284 m** | ≥0.05 m |
| stride | 0.527 m | **0.569 m** | ≥0.10 m |
| clearance | 17.6 mm | **32.5 mm** | ≥20 mm |
| double support | 4.42% | **4.91%** | ≥10% |
| flight | 20.66% | **12.96%** | ≤10% |
| longest same-foot sequence | 2.10 | **1.65** | ≤5 |

**Decision:** reject for promotion at 10/12. The clearance mechanism worked,
and flight moved materially toward walking, but double support remained below
half the frozen floor and flight remained 2.96 percentage points above its
ceiling. Because the metrics gate failed, visual approval is not reached and
seeds 22–23 and transfer remain blocked. Do not rerun v7 again for seed luck.
The next hypothesis, if pursued, must target support occupancy explicitly while
holding gate v2 and the corrected bilateral signal fixed.

**Artifacts:**
`outputs/walker_reward_v7_corrected_rerun/seed_21/checkpoints/final_model.zip`
and
`outputs/quality_studies_walker_reward_v7_corrected_20260729/comparison.json`.

## 2026-07-29 — V8 Scheduled Support Overlap: Support Recovered, Flight Fails

**Question:** can a reward paid only for scheduled double support recover the
gait gate's support occupancy without the standing and in-phase-hop exploits of
an unconditional double-support bonus?

**Constants:** v7's corrected bilateral-clearance signal, 0.55 s cycle, 0.6
stance duty, seed 21, 10M steps, PPO schedule, physics, randomization, and
frozen gait gate v2. **Only intervention:**
`phase_double_support_reward_weight: 0.5`, which pays when both feet contact
during the phase reference's 20% overlap, rather than whenever both feet happen
to contact.

**Result:** the run completed at 10,002,432 steps. Across 20 stochastic
episodes, double support rose from v7's 4.91% to **11.59%**, exceeding the 10%
floor. Contact-point slip remained compliant at **0.170 m/s**, displacement was
13.28 m, falls were 5%, stride was 0.535 m, and clearance was 34.5 mm. Flight
remained **22.04%**, however, above the frozen 10% ceiling. The 20 deterministic
episodes also showed 13.69% double support but 16.51% flight.

**Decision:** reject at 11/12 behavior criteria. The intervention validates
scheduled support as a real lever, but does not establish walking because flight
is still too frequent. No visual approval, seeds 22–23, or transfer evaluation
is permitted. Preserve gate v2; any successor must lower flight while retaining
the recovered support and slip.

**Artifacts:** `outputs/walker_reward_v8_support_overlap/seed_21/checkpoints/final_model.zip`.

## 2026-08-02 — Slip Ceiling: Recalibration Attempted, Threshold Unchanged

**Question:** `max_slip_speed: 0.18` was frozen when `target_velocity` was
0.15 m/s and is now applied at 1.0 m/s. The source comment on
`WALKER_GAIT_GATE` has required recalibration "from a reference gait measured at
the target speed" since 2026-07-26. Can that be done before the next candidate?

**The intended method is unavailable, and the reason is worth recording.** The
clearance floor was calibrated from an open-loop scripted gait (33.7 mm at the
study's own action scale). That worked because clearance is an *actuator
capability* measure: it survives a rollout that falls within a second, because
falling does not change how high the actuator can lift a foot. Slip is not a
capability measure. It only means anything during sustained balanced locomotion
at speed, and the only policies that do that are the candidates themselves.
Calibrating a gate from candidate measurements is precisely the error that made
gate v1 certify contact chatter. There is no third source, so the threshold was
not moved.

**What the measurement did establish.** The 2026-07-28 correction fixed the
*rotation* artifact by switching from foot-link origin to contact point. It did
not fix the *landing transient*: `gait_contact_point_slip_speed` averages the
whole contact phase, including the step where the foot is still arriving. The
tracker's own comment already recorded that transient at 1.034 m/s against
0.153 m/s for the rest of stance on reward_v4. The two corrections are on
orthogonal axes, and the cross cell had never been measured:

| | whole-phase | mid-stance |
|---|---|---|
| link origin | `gait_stance_slip_speed` | `gait_mid_stance_slip_speed` |
| contact point | `gait_contact_point_slip_speed` ← **gate v2** | *did not exist* |

Twenty stochastic episodes per checkpoint, both at 1.04 m/s mean forward speed:

| | whole-phase | mid-stance | transient share |
|---|---:|---:|---:|
| v7 corrected, link origin | 0.1949 | 0.1378 | 29% |
| **v7 corrected, contact point** | **0.1206** | **0.0764** | **37%** |
| v8, link origin | 0.2712 | 0.2276 | 16% |
| **v8, contact point** | **0.1667** | **0.1503** | **10%** |

**Why this matters.** The landing transient carries roughly the body's forward
speed, so it scales with locomotion speed; ideal mid-stance slip is zero at any
speed. The gated metric therefore inherits a speed-proportional term that the
quantity it is meant to measure does not have — which is the real mechanism
behind the suspicion that a ceiling set at 0.15 m/s misbehaves at 1.0 m/s. Worse
for gate hygiene, the transient's share is *gait-dependent* (37% for v7, 10% for
v8), so two candidates can be separated by how they land rather than by how much
they slide.

Median contact-point slip is 0.0088 (v7) and 0.0149 (v8) m/s: the foot is
planted to within a centimetre or two per second half the time, and the mean is
set by a small number of transient samples. A standing robot holding rest pose
measures 0.0065 m/s mean, so the instrument's own floor is ~25x below the
ceiling; the ceiling is not absurd on noise-floor grounds.

**Decision:** add `gait_mid_stance_contact_point_slip_speed` as **telemetry
only**. `max_slip_speed` stays 0.18 and stays on the whole-phase contact-point
metric. This follows the 2026-07-28 precedent exactly: a corrected instrument is
not swapped into a live gate with a candidate in view, because the question of
what else lands on the passing side has to be asked separately from the question
of what is physically correct. Both v7 and v8 pass 0.18 on both metrics, so no
decision to date turned on the difference — but v8's 6% margin is thin, and a v9
that reduces flight will spend more time landing, so the telemetry is in place
before it is needed rather than after.

**Lesson.** Two instrument corrections on orthogonal axes do not compose by
themselves. Fixing rotation in 2026-07-28 made the metric physically better and
left a second, independent contaminant untouched — and because the first fix was
framed as "slip is now correct", the second was invisible for five days. When
correcting a measurement, name the axis being corrected, so the axes not being
corrected stay visible.

**Artifacts:** measurement script and raw output under the session scratchpad;
metric added in `src/rl_framework/envs/locomotion/gait.py`.

## 2026-08-02 — V9 Flight Cost: Intervention Selected, Duplicate Rejected

**Question:** v8's only failing criterion was flight (22.04% against a 10%
ceiling). What is the single intervention that lowers it without giving back the
scheduled double support v8 recovered?

**A proposed "unscheduled flight penalty" was rejected as a duplicate.** The
idea was the symmetric complement of v8's phase-gated double-support reward:
charge flight only where the reference schedule does not expect it. With
`stance_duty: 0.6`, `_expected_stance` puts at least one foot in stance at every
phase — verified numerically, the schedule's expected flight fraction is exactly
0.0000, and `walker_bullet.py` says so in the docstring ("the two windows
overlap, producing double support and no flight phase"). So "flight outside the
schedule" is identical to "flight", and `flight_penalty_weight` has been
charging exactly that, unconditionally, at 0.5 since v7. The new term would have
been mathematically equal to an existing active one. A duty cycle below 0.5
would make the two distinct, but that is a different gait, not a different
penalty.

**The trade v8 made, priced from its own recorded metrics:**

| | per step |
|---|---:|
| phase_double_support earned (0.5 × 11.59%) | +0.0580 |
| extra flight cost (0.5 × [22.04% − 12.96%]) | −0.0454 |
| **net** | **+0.0125** |

The policy bought scheduled overlap with airtime because airtime was cheap. The
weight at which that trade is neutral is 0.64.

**Intervention:** `flight_penalty_weight: 0.5 → 1.0`, ~1.6x break-even, so it is
a gradient rather than a tie-breaker. Every other value is byte-identical to v8,
including `phase_double_support_reward_weight: 0.5`. Config:
`walker_reward_v9_flight_cost.yaml`; the diff against v8 is two lines, one of
them `experiment_name`.

**Guard:** the obvious failure mode of a large flight penalty is chatter — never
lift a foot, never fly. Gate v2 already blocks it with the 1.5–8.5 cadence band
and the 0.10 m stride and 0.02 m clearance floors, none of which were touched.

**Status:** not yet run. Seed 21, 10M, gate v2 frozen. Seeds 22–23 and transfer
remain blocked unless seed 21 clears all twelve criteria and visual review.

## 2026-08-02 — V9 Flight Cost: Flight Recovered, Support Given Back

**Question:** v8 cleared the double-support floor but flew 22.04% against a 10%
ceiling. Does doubling the price of flight remove the excess airtime while
keeping the scheduled overlap v8 recovered?

**Constants:** seed 21, 10M PPO steps from scratch, 0.15→1.0 m/s ramp, 0.55 s
cycle, 0.6 stance duty, gate v2, and every other reward, physics, randomization
and optimizer setting. **Only intervention:** `flight_penalty_weight: 0.5 →
1.0`, chosen at ~1.6x the 0.64 break-even weight computed from v8's own reward
economics. The config diff against v8 is two lines.

**Result:** training completed at 10,002,432 steps. Twenty stochastic and 20
deterministic episodes completed with no falls.

| stochastic metric | v7 corrected | v8 | **v9** | gate |
|---|---:|---:|---:|---:|
| flight | 12.96% | 22.04% | **12.39%** | ≤10% |
| double support | 4.91% | 11.59% | **8.88%** | ≥10% |
| single support | 82.13% | 66.37% | **78.73%** | — |
| contact-point slip | 0.124 | 0.170 | **0.153** | ≤0.18 |
| displacement | 13.87 m | 13.28 m | **14.29 m** | ≥1 m |
| falls | 0% | 5% | **0%** | ≤30% |
| stride | 0.569 | 0.535 | **0.592 m** | ≥0.10 |
| clearance | 32.5 mm | 34.5 mm | **22.3 mm** | ≥20 mm |
| cadence /100 | 5.99 | — | **5.93** | 1.5–8.5 |

**Decision:** reject at 11/13. Deterministic scored 12/13 (flight 9.77%, under
the ceiling; double support 9.33% the sole miss), but the gate evaluates
stochastic, and there both support criteria fail.

**The intervention did exactly what it was priced to do, and that is the
finding.** It removed 9.65 points of flight — almost precisely the 9.08 that v8
had added — and gave back 2.71 points of double support. v8 and v9 now bracket
the target without either reaching it. Read through the support decomposition,
v8 converted 15.8 points of single support into +6.7 double and +9.1 flight;
v9 converted most of it back. A scalar on either term moves both.

**Where the shortfall actually is — not aiming, duration.** The phase telemetry
rules out the obvious explanation:

- `reward_phase_contact_mean` 0.869 at weight 1.0 → the policy matches the
  reference contact schedule on 86.9% of steps;
- `reward_phase_double_support_mean` 0.0422 at weight 0.5 → 8.44% of all steps
  are simultaneously in the overlap window *and* in double support;
- that is **95.0% of the policy's total double support**, so essentially all of
  the overlap it produces is already correctly scheduled.

The policy is not failing to aim at the window. It fills only **42.2% of the
20% window** the schedule provides, and would need 50% to reach the 10% gate.
The deficit is how long both feet stay down, not when they do.

**Watch item:** clearance fell 34.5 → 22.3 mm, now 2.3 mm above its floor. Part
of how v9 bought reduced airtime was by lifting less. Cadence (5.93) and stride
(0.592 m) are unharmed, so this is not yet chatter, but it is the chatter
direction, and a successor that pushes the same lever harder should be expected
to fail clearance before it delivers support.

**Telemetry check:** the new mid-stance contact-point slip read 0.105 against
the gated whole-phase 0.153 — a 31% transient share, inside the 10–37% range
measured on 2026-08-02. Slip passed on both metrics and remained non-binding,
as predicted when it was added.

**Lesson.** Pricing an unwanted behaviour out works, and buys nothing on its own
if the wanted behaviour shares a budget with it. Flight, single support and
double support are three states summing to one; v8 and v9 each moved mass
between them with a scalar and neither could reach a corner that constrains two
of the three at once. The measurement that mattered was not either failing
metric but the window-occupancy ratio, which separated "the policy does not know
where the overlap should be" (false — 95% correctly placed) from "the overlap
the schedule asks for is shorter than what the gate demands the policy realize"
(true).

**Artifacts:**
`outputs/walker_reward_v9_flight_cost/seed_21/checkpoints/final_model.zip` and
`outputs/walker_reward_v9_flight_cost/seed_21/eval_gate_v2.json`.

## 2026-08-02 — Gate v2 Support Floors Re-Grounded Absolutely (No Value Changed)

**Question:** the next candidate changes `stance_duty`, and gate v2's 10%
double-support floor was derived as *half the nominal overlap implied by
`stance_duty: 0.6`*. Does the floor move with the schedule?

**No, and the reason is the gate's purpose.** A floor indexed to the commanded
schedule can be passed by commanding a shorter one, so the gate would certify
progressively less walking as the schedule relaxed. That is the same failure
class as gate v1, which calibrated from whatever the system happened to produce.
What a promotion gate must certify is walking; the phase schedule is a training
device, not the definition of the target.

**Re-grounding, absolute:** human walking holds roughly 20% double support per
cycle at comfortable speed, declining toward zero at the walk-run transition.
The 10% floor is half that — conservative for a 65.9 kg Atlas-class biped at the
~1.0 m/s target, and still strictly excluding running, which has no double
support by definition. The 10% flight ceiling was never a schedule quantity at
all: walking has no flight phase, and the allowance exists for raw-contact
estimation noise.

**What changed:** the justifying comment, and a regression test
(`test_walker_support_thresholds_do_not_track_the_commanded_schedule`) that pins
v9's failing 8.88% as failing at commanded duties from 0.55 to 0.9, with a
passing 15% control so the assertion is not vacuous. **`gate_version` stays 2
and no threshold value moved**, so this is not a gate change with a candidate in
view — the accept/reject set is identical. Only the argument for it is now one
that survives a schedule change.

**Lesson.** A threshold derived from a configurable quantity inherits that
quantity's mutability whether or not anyone intended it. The derivation read as
principled ("half the nominal overlap") and was in fact parameterised by a knob
the next experiment was about to turn. When freezing a gate, check whether its
justification names anything a future candidate can edit.

## 2026-08-02 — V10 Stance Duty: Lengthen The Window The Policy Already Hits

**Question:** v9 places 95.0% of its double support correctly inside the
scheduled window but fills only 42.2% of that window. Does a longer window
produce more realized overlap, given the policy already tracks the schedule at
86.9%?

**Why not the reward weight.** Raising
`phase_double_support_reward_weight` pays more for a window the policy already
hits accurately — the deficit measured is duration, not aim — and v8 measured
what that pressure costs: +6.7 points of double support bought with +9.1 points
of flight. The mechanism-matched lever is the window.

**Constants:** seed 21, 10M steps from scratch, 0.15→1.0 m/s ramp, 0.55 s cycle,
gate v2, and every reward weight including `flight_penalty_weight: 1.0`.
**Only intervention:** `gait.stance_duty: 0.6 → 0.65`. The config diff against
v9 is two lines.

Nominal double support is `2 * stance_duty - 1`, verified numerically against
`_expected_stance`: 20% → 30%, with nominal flight still exactly 0.0000. At
v9's observed 42.2% window occupancy that projects to 12.7% realized overlap,
clearing the 10% floor with margin.

**Declared risk:** the swing window falls from 0.220 s to 0.193 s of the cycle.
v9's clearance was already 22.3 mm against a 20 mm floor, so clearance is the
expected failure mode if this misses. The correct response to that outcome is
*not* to lengthen `cycle_period_s` in the same run; that would be a second
intervention and would make the result unattributable.

**Status:** launched, not yet evaluated. Seeds 22–23, transfer, and visual
approval remain blocked pending all thirteen stochastic criteria.

## 2026-08-02 — V10 Stance Duty: Rejected, And The Projection Was Wrong

**Question:** v9 filled 42.2% of the 20% overlap window its schedule provided.
Does a 30% window (`stance_duty: 0.65`) yield proportionally more realized
double support?

**Result:** no. Rejected at **10/13**, worse than v9's 11/13. Training completed
at 10,002,432 steps; 20 stochastic and 20 deterministic episodes.

| stochastic metric | v9 | **v10** | gate |
|---|---:|---:|---:|
| double support | 8.88% | **10.00%** | ≥10% |
| flight | 12.39% | **27.38%** | ≤10% |
| single support | 78.73% | **62.62%** | — |
| foot clearance | 22.3 mm | **12.4 mm** | ≥20 mm |
| contact-point slip | 0.153 | **0.327** | ≤0.18 |
| stride | 0.592 m | **0.396 m** | ≥0.10 |
| displacement | 14.29 m | **11.36 m** | ≥1 m |
| falls | 0% | **20%** | ≤30% |
| episode steps | 800 | **691.9** | ≥600 |
| schedule match | 0.869 | **0.704** | — |

**The projection failed at its central assumption.** It treated the 42.2%
window occupancy as a property of the policy that would carry to a longer
window, projecting 12.7% realized overlap. Measured occupancy came out at
**22.4%**, and the absolute in-window double support *fell*, 8.44% → 6.73%.
Occupancy is not conserved across window lengths; it is not a policy constant.

**The double-support "pass" is not evidence the mechanism worked.** It reads
exactly 0.1000, on the threshold, and the scheduled share of that overlap fell
from **95.0% to 67.3%** — a third of v10's double support now occurs at phases
the schedule does not ask for. v9 produced less overlap but placed essentially
all of it correctly; v10 produces marginally more and places a third of it
wrong. On the quantity the intervention targeted — scheduled overlap — v10 is
strictly worse.

**Mechanism: stance duty and swing time are one knob, not two.** Commanding 65%
stance leaves 35% of the 0.55 s cycle for swing (0.193 s, from 0.220 s). The
declared risk was clearance, and clearance is what broke: the bilateral
clearance reward collapsed 0.143 → 0.058 per step and mean clearance halved to
12.4 mm, less than two thirds of its floor. Without lift there is no real step,
so single support collapsed 16.1 points — and that mass went to **flight**, not
to double support. Stride fell a third, slip doubled, and the policy lost the
schedule it had been tracking at 86.9%.

**Decision:** reject. Do not raise `stance_duty` further, and do not rescue this
by lengthening `cycle_period_s` — the pre-declared reason for not compensating
in the same run was to keep the result attributable, and it is: the failure is
specifically that swing time bought the overlap window.

**Lesson.** A ratio measured under one setting of a parameter is not a constant
to extrapolate along that parameter. The projection table in the v10 config
header multiplied a measured occupancy by three different nominal overlaps as
though the two factors were independent; they are coupled through swing time,
and the coupling is strong enough to reverse the sign of the intended effect.
The tell was available beforehand — the same header declared clearance as the
expected failure mode, which is to say it already contained the reason the
arithmetic could not hold. When a projection and its own risk note disagree,
the risk note is describing a coupling the projection omitted.

**Artifacts:**
`outputs/walker_reward_v10_stance_duty/seed_21/checkpoints/final_model.zip` and
`outputs/walker_reward_v10_stance_duty/seed_21/eval_gate_v2.json`.

**Standing after v10:** v9 remains the best candidate at 11/13, failing only the
two support criteria. Three levers have now been tried against them —
scheduled-overlap reward (v8), flight price (v9), and window length (v10) — and
each moved mass between flight, single and double support without reaching the
corner where both pass. No further single-scalar variant on this reward
structure is justified without a new measured mechanism.

## 2026-08-02 — Telemetry: What Terminates Double Support (No Training Budget)

**Question:** three levers have failed the same two support criteria — the
scheduled-overlap reward (v8), the flight price (v9), and the window length
(v10). Before a fourth, what actually ends a double-support interval? Following
the 2026-07-26 precedent, where foot-placement and stance-phase analyses
rejected reward candidates before training.

**Method:** the v9 checkpoint (best at 11/13), 20 stochastic episodes, 791
double-support (DS) intervals. A DS interval opens when the *leading* foot lands
while the *trailing* foot is still loaded, and closes when either foot breaks
contact. PD `POSITION_CONTROL` means the commanded target is known exactly, and
`getJointStates` exposes `appliedJointMotorTorque` against a known per-joint cap,
so "the policy lifted the foot" and "the leg could not hold" are separable.

### Finding 1 — double support is a 1–3 step impact transient, not a phase

| interval length | share |
|---|---:|
| 1 control step | 48.3% |
| 2 control steps | 43.2% |
| 3 control steps | 8.5% |
| 4+ | **0.0%** |

Not one interval in 791 exceeded 3 control steps (0.05 s). **The scheduled
overlap window is 6.6 control steps (0.11 s).** The
`phase_double_support_reward_weight` term has therefore been paying for a state
the gait cannot occupy, by a factor of 4.4 — this is a defect in the schedule's
target, not in the weight, and it explains why v8 and v10 both failed to convert
window length into realized overlap.

### Finding 2 — but the *gate* floor is nearly in reach

DS fraction decomposes exactly as cadence x mean interval length:

    5.931 touchdowns/100 steps  x  1.497 steps  =  8.88%
    to clear the 10% floor:        1.686 steps  =  +0.189 steps (+12.6%)

The 10% gate needs about a fifth of a control step more mean overlap. The 6.6
step schedule and the 10% gate are two very different asks, and they had been
treated as one.

### Finding 3 — the handover is an impact, and the trailing ankle absorbs it

Vertical load at DS onset, against 646 N body weight:

| | force | x BW |
|---|---:|---:|
| leading foot | 894.7 N | 1.38 |
| trailing foot | 486.7 N | 0.75 |
| **combined** | **1381.4 N** | **2.14** |

A walk shares weight across the overlap; this lands on it. Consistently, 19.8%
of intervals end with the *leading* foot lifting — the new foot bounces rather
than accepting load — against 70.7% ending normally with the trailing foot.

Torque saturation is **specific to double support, and specific to the ankle**:

| joint | cap | DS mean | SS mean | >99% cap in DS | >99% cap in SS |
|---|---:|---:|---:|---:|---:|
| hip | 190 | 0.726 | 0.748 | 47.6% | 46.4% |
| knee | 220 | 0.499 | 0.398 | 9.0% | 0.6% |
| **ankle** | **100** | **0.647** | **0.550** | **58.9%** | **21.2%** |

The hip is near-saturated in *all* stance, so its saturation says nothing about
double support. The ankle nearly triples its at-cap rate in DS.

### Finding 4 — two headline correlations were duration artifacts

`target_delta` and `sat_max` accumulate over an interval, so they rise with
duration mechanically. Recomputed per step, both reverse sign:

| | r vs duration (total) | r vs duration (per step) |
|---|---:|---:|
| `target_delta` | +0.633 | **−0.272** |
| `sat_max` | +0.376 | **−0.567** |

Per step, **more saturation means shorter double support** — the direction
consistent with a leg being unable to hold, and the opposite of what the raw
numbers suggested. Recorded because the raw +0.633 would have supported a
"policy chooses to lift" reading that the control refutes.

### Finding 5 — the torque probe is inconclusive, and its caveat was pre-declared

Running the unchanged v9 policy with more torque headroom (no retraining) was
meant to be decisive. It is not:

| variant | intervals | mean steps | max | DS fraction |
|---|---:|---:|---:|---:|
| baseline | 419 | 1.59 | 3 | 9.02% |
| ankle x2 | 158 | 1.18 | 3 | 3.42% |
| all x2 | 56 | 1.16 | 2 | 3.47% |
| all x4 | 17 | 1.00 | 1 | 3.32% |

More torque made double support *rarer and shorter*. But the interval count
collapsing 419 → 17 shows the gait itself fell apart: the policy was trained
under the baseline caps and is off-distribution under changed dynamics, so this
cannot separate "torque is not the constraint" from "this policy cannot exploit
extra torque." The script declared in advance that a null result would be weak
evidence, and it is. **It does not license raising the caps, and does not
exonerate them either.** A real test requires retraining.

### Decision

The reward *weights* are exhausted — no further single-scalar variant on this
structure is justified, which is what this study was run to determine. Two
distinct defects are now separable:

1. **The schedule asks for a state that cannot occur.** 6.6 steps of commanded
   overlap against a 3-step mechanical ceiling. Any reward keyed to that window
   is paying for an unreachable target.
2. **The handover is an impact.** 2.14x body weight at onset, a leading foot
   that bounces one time in five, and a trailing ankle at its cap three times as
   often as in single support.

Actuation is now the leading hypothesis, but it is a hypothesis, not a result.
The ankle's 100 N·m cap is sourced from `atlas_v3.urdf` effort values, so raising
it is a **modelling change, not a tuning knob**, and should be argued as such
rather than slipped in as a weight.

**Lesson.** The gate floor (10%) and the schedule's window (20% of cycle,
6.6 steps) had been treated as one target for three experiments. They differ by
4.4x in what they demand, and only one of them is reachable. Decomposing the
metric (`DS fraction = cadence x interval length`) showed the gate needs +0.19
control steps while the schedule needs +3.6 — a distinction no amount of weight
tuning would have surfaced, because both were being pushed by the same term.

**Artifacts:**
`outputs/walker_reward_v9_flight_cost/seed_21/double_support_telemetry.json`.

## 2026-08-02 — Telemetry Round 2: The Impact Hypothesis Dies, And The Corner May Not Exist

Three follow-up studies, no training budget. The first was proposed at the end
of the previous entry and is refuted by its own measurement.

### Study A — landing impact does not predict anything about double support

The previous entry found the handover is an impact (2.14x body weight) and
suggested a landing-softness reward. Per the 2026-07-26 precedent, a reward may
not be proposed from a predictor that has not been shown to predict, so this
tested it first. Interval length takes only three values, so Pearson r is the
wrong tool; both outcomes were treated as classification with rank-based AUC.

**Outcome A, does the interval last >=2 steps:**

| predictor | AUC |
|---|---:|
| `land_vz` (foot vertical velocity at touchdown) | 0.434 |
| `combined_bw` (the 2.14x impact itself) | 0.444 |
| `lead_force` | 0.483 |
| `pelvis_z` | **0.295** |
| `land_vx` | **0.698** |

Landing impact sits in the null band, and `land_vz` points the *wrong way* —
softer landings gave marginally shorter intervals. **A landing-softness reward
is not justified.** What does discriminate is pelvis height (lower pelvis, longer
overlap) and horizontal foot speed at touchdown.

**Outcome B, does the leading foot bounce (19.8% of intervals):**

| predictor | AUC |
|---|---:|
| `trail_force` | 0.776 |
| `pelvis_vz` | 0.743 |
| `trail_ankle_sat` | 0.733 |
| `land_vz` | 0.479 |

Bounces are predicted by the *trailing* leg's state, not by how hard the leading
foot lands. A bounce is a failure to unload, not a hard landing.

### Study B — the decomposition, corrected

The previous entry wrote `DS fraction = cadence x mean interval`. That is wrong
as stated: cadence (debounced alternating touchdowns, both feet) is not the same
quantity as the double-support interval *rate*, and the raw touchdown count
over-reports by ~3.5x. The identity that actually holds is

    DS fraction = (DS interval rate) x (mean interval length)

verified to err 0.0000 on all four checkpoints:

| run | duty | DS rate /100 | mean interval | DS fraction |
|---|---:|---:|---:|---:|
| v7corr | 0.60 | 4.06 | 1.21 | 4.90% |
| v8 | 0.60 | 6.19 | 1.98 | 12.24% |
| v9 | 0.60 | 5.67 | 1.59 | 9.02% |
| v10 | 0.65 | 7.92 | 1.35 | 10.73% |

Interval length does not shrink as rate rises (r = +0.222, n=4), so the rate
lever survives its screen — the failure mode that killed v10 does not obviously
repeat. But n=4 makes this a screen for a disqualifying negative, not a
confirmation.

### Study C — no policy has ever reached the corner

Twenty-four existing checkpoints (every 2M steps across four runs), six
stochastic episodes each, scored only on the two failing criteria:

**Zero of 24 satisfy flight <=10% and double support >=10% together.**

And the two are *positively* coupled across mature policies — the correlation
strengthens as training matures, so it is not an immaturity artifact:

| subset | r(DS, flight) | n |
|---|---:|---:|
| all checkpoints | +0.442 | 24 |
| mature (>=8M) | +0.554 | 12 |
| final only | **+0.636** | 8 |

Repeat measurements of the same policy (`ppo_model_9999960` vs `final_model`)
differ by 0.08–0.59pp on DS and 0.16–0.97pp on flight, so the between-run
spread is well outside sampling noise.

Closest five, by total violation (DS shortfall + flight excess):

| run | DS | flight | violation |
|---|---:|---:|---:|
| **v9** | 9.54% | 11.77% | **0.0223** |
| v9 | 9.14% | 12.74% | 0.0360 |
| v7corr | 4.96% | 12.23% | 0.0727 |
| v7corr | 5.04% | 13.10% | 0.0806 |
| v8 | 12.42% | 20.17% | 0.1017 |

### Decision

Reaching the gate requires moving double support up and flight down —
*opposite* directions — against a measured positive coupling among every
converged policy this project has produced. Combined with the mechanical
interval ceiling (1–3 control steps against a 6.6-step commanded window) and the
DS-specific ankle saturation, the evidence says the corner is not reachable by
reward shaping in this actuation regime. **Stop tuning rewards here.**

The honest limit of that claim: eight mature policies from four closely related
reward structures is not the space of all gaits, and a correlation over n=8 is
not a proof of infeasibility. It is strong enough to stop spending 28-minute
runs on reward weights, not strong enough to declare the problem impossible.

**Next is a modelling question, not a tuning one.** The ankle's 100 N·m cap is
sourced from `atlas_v3.urdf` effort values; it is the joint that saturates
specifically during double support (58.9% at cap vs 21.2% in single support) and
that predicts bounces (AUC 0.733). Raising it changes what robot is being
claimed, so it needs an explicit decision rather than a config edit — and the
no-retrain probe already showed it cannot be tested without retraining.

**Lesson.** Two entries ago the recommendation was a landing-softness reward,
argued from a real measurement (2.14x body weight) that turned out to predict
nothing. A number can be true, striking, and causally irrelevant at once. The
precedent that saved the run was procedural, not clever: measure that the
predictor predicts before proposing the reward.

**Artifacts:** scratchpad scripts; the 24-checkpoint sweep is reproducible from
existing outputs.

## 2026-08-02 — Gate v3: The Objective Changed, So The Support Criteria Did

**This is a gate change made with a candidate in view, which this project
otherwise forbids.** The justification has to be stated plainly enough that a
later reader can reject it if it does not hold.

**What changed:** the project owner redefined the target. The goal is a
framework that demonstrably improves a locomotion policy over iterations, and
running is an acceptable — explicitly preferred — outcome. Gate v2's
`min_double_support_fraction: 0.10` and `max_flight_fraction: 0.10` encoded
*walking specifically*. They were correct for the old objective and are the
wrong question for the new one.

**What did not change it:** v9's numbers. No v3 threshold was placed using
them. The test of whether this was a goalpost move is whether the new
thresholds were derived from degenerate cases or from a candidate — they were
derived from degenerate cases, and the anti-degenerate work the old criteria did
is preserved rather than dropped.

**The three changes:**

1. `min_double_support_fraction` **removed, not relaxed.** Running has zero
   double support by definition, so any floor forbids the preferred gait.
2. `max_flight_fraction` **0.10 → 0.60**, its pre-v2 value, which had an
   independent derivation the v2 tightening discarded: open-loop scripted gaits
   at this robot's own settings measured 17–56% flight. Human sprinting peaks
   near 40%. The ceiling now excludes only degenerate leaping.
3. `max_contact_duty_imbalance: 0.15` **added**, and this is what actually
   replaces the removed criteria. The 2026-07-28 entry recorded the real hazard:
   an asymmetric bound (right foot in contact 27.3% vs left 15.0%, 57.6% flight,
   0.1% double support) that a naive gate scores perfectly. The old flight
   ceiling excluded it only as a side effect, using flight as a proxy for
   asymmetry. A symmetry criterion targets the defect directly, so the flight
   ceiling no longer has to do two jobs.

   Threshold derived independently of any candidate: 0.15 means one leg carries
   57.5% of stance and the other 42.5% — the line past which a gait is
   meaningfully one-legged. Validity check, *not* calibration: the 2026-07-28
   bound measures 0.289 and is excluded; healthy alternating gaits measure ~0.02.

Cadence band, stride, clearance, progress, slip, survival, fall rate,
displacement, peak height and same-foot-sequence limits are **all unchanged**.
Every guard against contact chatter, self-launching, standing and sliding is
retained; the loosening is confined to the two walk-specific criteria.

`gait_contact_duty_imbalance` is added as an episode metric (the per-step value
already existed for the reward) and propagates to diagnostics and TensorBoard.

**Regression tests:** the frozen-contract test now asserts
`min_double_support_fraction` is *absent* rather than any value; the bound test
asserts the bound passes the loosened flight ceiling and is rejected by symmetry
instead, so symmetry is load-bearing rather than incidental; a new test asserts
a symmetric gait with 35% flight **passes**, guarding the other direction so the
loosening is not cosmetic; and the schedule-independence test was rewritten
against the surviving criteria with a passing control so it is not vacuous.

**Result:** v9 seed 21 scores **13/13 under gate v3** — 800 steps, 0% falls,
14.29 m at 1.072 m/s, 0.592 m strides, symmetry 0.0214 against the 0.15 limit.
Double support is 8.88% and is no longer gated.

**Lesson, and it is about process rather than gait.** Four training runs and two
telemetry rounds went into the 10%/10% corner. Gate v2's support criteria were
introduced on 2026-07-29 as a schedule-derived detail, re-grounded on 2026-08-02
in human walking biomechanics — each step locally defensible, and the net effect
was a stricter target than the plan's own stated objective ("repeatable
alternating-foot locomotion"), which v9 had already met. The failure was never
asking whether the gate still encoded the goal. A gate is a proxy; proxies drift
from objectives silently, and nothing in the measure-first discipline catches it,
because that discipline is about how to answer the question rather than whether
it is the right one.

## 2026-08-02 — V9 Across Three Seeds: 2/3 Pass Gate v3

**Question:** is v9's result robust across seeds, or was seed 21 lucky? Seeds
22 and 23 trained on the identical config — `--seed` overrides only the global
and environment seed, and `num_envs` was held at 24 (running the two in parallel
would have oversubscribed the machine, and halving workers would have changed
the effective batch size and broken comparability).

| seed | steps | falls | disp | speed | stride | clearance | slip (gated) | flight | symmetry | gate v3 |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 21 | 800 | 0% | 14.29 m | 1.07 m/s | 0.592 | 22.3 mm | 0.1534 | 12.4% | 0.021 | **13/13 PASS** |
| 22 | 800 | 0% | 13.99 m | 1.05 m/s | 0.580 | 27.8 mm | 0.1570 | 13.7% | 0.027 | **13/13 PASS** |
| 23 | 754 | 10% | 12.90 m | 1.03 m/s | 0.531 | 33.8 mm | 0.2178 | 21.9% | 0.023 | 12/13 fail: slip |

**All three learned to run.** Every seed reaches ~1.0 m/s over 12.9–14.3 m with
0.53–0.59 m strides, symmetric legs (0.021–0.027 against a 0.15 limit) and
proper alternation. Seed variation shows up as a spread in *style* — seed 23
lifts higher (33.8 mm vs 22.3) and flies more (21.9% vs 12.4%) — not as the
difference between locomotion and collapse. This is the first three-seed
walker result in the project where every seed produced real locomotion.

**Seed 23's single failure lands on the one threshold documented as
uncalibrated.** `max_slip_speed: 0.18` was frozen when `target_velocity` was
0.15 m/s and is applied here at 1.03 m/s, on a metric that averages the whole
contact phase including the landing transient. Seed 23's breakdown:

| | value |
|---|---:|
| whole-phase contact-point slip (gated) | 0.2178 — fails by +0.0378 |
| mid-stance contact-point slip (telemetry) | 0.1283 — would pass with 0.0517 spare |
| landing-transient share | **41.1%** |

That is the largest transient share measured (previous range 10–37%), and it is
coherent with seed 23's own gait: it lifts higher and flies more, so it lands
harder, so the transient is larger. The metric penalises it for how it lands,
not for how much its feet slide.

**Decision: the threshold is NOT moved and the metric is NOT swapped.** The
telemetry added on 2026-08-02 exists precisely for this case, and it says seed
23 would pass on the uncontaminated measure — which is exactly why changing
either now would be indefensible. The 2026-07-28 precedent is explicit: a
corrected instrument is not swapped into a live gate with a candidate in view,
because the question of what else lands on the passing side has to be asked
separately from the question of what is physically correct. Seed 23 *is* the
candidate in view. Gate v3 was changed hours earlier on the strength of an
objective change from the project owner; doing it again on the strength of an
inconvenient result is a different act entirely, and the distinction is the
whole reason the first one was defensible.

**Open, and it should be settled without a candidate in view:** switching the
slip gate from `gait_contact_point_slip_speed_mean` to
`gait_mid_stance_contact_point_slip_speed_mean` while keeping 0.18 is arguable
on physical grounds alone — the transient is not sliding, it scales with speed,
and its share varies 10–41% by gait, so the gated metric can separate two
policies on landing dynamics rather than on sliding. That is the same shape of
argument as the 2026-07-28 link-origin → contact-point correction, which was
made without changing the number. It is left open here deliberately.

**Result:** v9 is a three-seed result with 2/3 passing. Seeds 21 and 22 are
eligible for visual review and transfer evaluation.

## 2026-08-02 — Gate v4, Visual Review, And Transfer: Flat Is Solved, Terrain Is Not

### Gate v4 — the slip criterion moves to the mid-stance metric

**Decided by the project owner**, on the grounds that the whole-phase metric was
not providing the feedback it was introduced to provide. That reading is
correct: the criterion exists to catch a foot *sliding under load*, and 10–41%
of what it reported was a landing transient — the foot still moving as it
arrives, which is not sliding, scales with locomotion speed, and varies by gait.

`max_slip_speed` stays **0.18**. Correcting an instrument is not a reason to
move a threshold, exactly as in the 2026-07-28 link-origin → contact-point
change. Against the corrected metric 0.18 is a *stricter* test of sliding, since
the contamination only ever inflated the reported value.

**Disclosure and the audit the precedent requires.** This change moves a
candidate across a line: v9 seed 23 goes 12/13 → 13/13. The 2026-07-28
requirement is not "never switch" but "when correcting an instrument moves a
candidate across a line, check what else is now on the passing side". Every
checkpoint with a stored evaluation was re-scored under both metrics:

| run | whole-phase | mid-stance | other criteria | v3 | v4 |
|---|---:|---:|---|---|---|
| v10 seed 21 | 0.3269 | 0.2701 | **fail** | . | . |
| v9 seed 21 | 0.1534 | 0.1053 | pass | P | P |
| v9 seed 22 | 0.1570 | 0.0890 | pass | P | P |
| v9 seed 23 | 0.2178 | 0.1283 | pass | . | **P** |

**Exactly one crossing, and it is the intended one.** v10 still fails — it also
fails clearance, so slip was never its deciding criterion. v7corr (0.1206 /
0.0764) and v8 (0.1667 / 0.1503) pass under either metric and do not move.

### Visual review — all three seeds pass

Rendered as GIFs via imageio/PIL rather than `RecordVideo`, which needs MoviePy;
adding a dependency for a review artifact is not warranted.

Seed 21/22/23 flat rollouts all ran the full 800 steps for 13.97–14.19 m with
peak torso height 0.683–0.693 against the 1.0 limit. A cropped filmstrip over
one full gait cycle shows legs scissoring in clear alternation, knees flexing,
feet lifting clear of the ground, torso upright, and arms counter-swinging.
**None of the tracked exploits is present**: no prone dragging, no
sliding-without-stepping, no launching, no same-foot tapping.

### Transfer suite — flat 3/3, everything else 0/3

Twenty stochastic episodes per terrain per seed:

| terrain | seeds passing | steps | falls | displacement |
|---|---|---:|---:|---:|
| flat | **3/3** | 754–800 | 0–10% | 12.90–14.29 m |
| uneven (2.5 cm) | 0/3 | 170–178 | 95–100% | 1.70–1.95 m |
| obstacles (10 cm) | 0/3 | 111–122 | 100% | 1.62–1.65 m |
| push recovery (180 N) | 0/3 | 404–486 | 100% | 6.65–7.82 m |

**This is a flat-ground specialist, and that is the expected result rather than
a defect**: every one of these policies trained with `terrain.preset: flat` and
no curriculum, so this measures zero-shot transfer, which nothing in training
asked for. It is a baseline, and now a measured one.

Push recovery is the informative case. Per-push recovery is **98.2–100%** and
episodes last 404–486 steps covering 6.6–7.8 m, yet 100% of episodes eventually
end in a fall. The policy absorbs individual 180 N pushes and survives them by
well over the 30-step recovery window; what it lacks is the ability to keep
doing so indefinitely. That is a much smaller gap than uneven or obstacles,
where it falls within ~2–3 seconds.

**Standing:** v9 is a three-seed, visually-approved, flat-terrain result at
13/13 on gate v4. The next iteration target is terrain, not reward: train with
the existing terrain curriculum rather than flat-only, and re-run this same
suite. That is a direct test of the stated objective — a framework that improves
a policy over iterations — with a measured 0/3 baseline to beat.

**Artifacts:** `outputs/walker_reward_v9_flight_cost/seed_*/transfer_suite.json`,
`outputs/walker_reward_v9_flight_cost/visual_review/`.

## 2026-08-06 — V11 Uneven Continuation: Specialisation, Not Generalisation

**Question:** v9 was a flat-ground specialist with a measured 0/3 zero-shot
baseline off flat. Does continuing it on uneven terrain make it better, and does
that improvement carry to terrain it still has not seen?

**Constants:** seed-matched continuation from each v9 checkpoint, 5M steps,
identical reward/physics/optimizer. **Only intervention:** `terrain.preset:
flat → uneven` at 2.5 cm, matching the evaluation terrain exactly. The velocity
ramp was removed and `target_velocity` pinned at 1.0 (v9's final value), because
`VelocityTargetRampCallback` measures its ramp from the *continuation's* start
and would otherwise have reset the target to 0.15 and re-ramped it. Resume
provenance reported exactly three intended drifts and nothing else.

**Result, 20 stochastic episodes per terrain per seed:**

| terrain | steps v9 → v11 | falls v9 → v11 | displacement v9 → v11 | |
|---|---:|---:|---:|---|
| flat | 785 → **712** | 3% → **22%** | 13.72 → 13.76 | **worse** |
| uneven | 174 → **410** | 98% → **65%** | 1.79 → **6.62** | **much better** |
| obstacles | 116 → 113 | 100% → 100% | 1.63 → 1.62 | **unchanged** |
| push recovery | 451 → **390** | 100% → 100% | 7.29 → **6.78** | **worse** |

**Gate passes fell from 3/12 to 2/12.** By the gate, this iteration made things
worse.

**Three separate findings, and they do not point the same way.**

1. **The trained terrain improved a lot and still failed.** Uneven survival more
   than doubled (174 → 410 steps), falls dropped 98% → 65%, and displacement
   nearly quadrupled (1.79 → 6.62 m). That is a large, real gain from one
   iteration. It is also nowhere near the 30% fall limit, so it is 0/3 both
   before and after — the gate cannot see the progress.

2. **Zero transfer to obstacles.** 116 → 113 steps, 100% falls, displacement
   unchanged to two decimals. Training on 2.5 cm undulation taught the policy
   nothing whatsoever about a 10 cm step. At ~1 m/s the first obstacle at x=1.2
   arrives around step 112, which is exactly where both versions fall: it walks
   into the obstacle and goes down, before and after.

3. **Flat regressed, and push recovery with it.** Flat falls went 3% → 22%,
   costing seed 23 its flat pass, and every seed got leapier (flight 12.4% →
   20.9%, 13.7% → 20.7%, 21.9% → 27.7%). Displacement held at ~13.7 m, so the
   policy still covers the ground — it just falls more doing it. Push recovery
   moved the same direction. This is ordinary catastrophic forgetting: the
   higher-flight gait that copes with undulation is worse on the flat ground it
   used to own.

**What this says about the actual objective.** The framework demonstrably
improves the thing it is trained on — a 3.7x displacement gain on uneven from a
single 5M-step iteration is not a subtle effect. It does **not** generalise to
unseen terrain, and gains on a new task come out of performance on the old one.
"More iterations" buys depth on the trained distribution, not breadth.

**Decision:** do not continue the sequential-stage approach to obstacles. It
would very likely repeat the pattern — obstacles improve, uneven and flat decay
— and end with a policy good at nothing in particular. The standard remedy for
both defects at once is **mixed-terrain training**: sample terrain per episode
so one policy sees the whole distribution, rather than staging one terrain at a
time.

**Blocker for that, and it is a real code change rather than a config edit.**
`WalkerBulletEnv._terrain_preset` is read once in `__init__` and never
refreshed, and `update_live_params` has no `terrain` section, so terrain cannot
vary per reset or per curriculum step. Mixed-terrain training requires either
per-reset terrain sampling in the env or per-worker terrain assignment through
`_build_single_env(env_cfg, rank=...)`. That is the next piece of work, and it
is framework capability rather than tuning.

**Lesson.** A staged continuation is the right tool when the stages compose —
balance then velocity then gait each built on the last. It is the wrong tool
when the stages *compete*, and terrain types compete: the gait that handles
undulation is not the gait that is most stable on flat. The tell was available
in advance and was not checked — nothing about flat and uneven suggests one is a
prerequisite for the other, unlike balance for locomotion.

**Artifacts:** `outputs/walker_reward_v11_uneven_terrain/seed_*/transfer_suite.json`.

## 2026-08-13 — V12 Mixed Terrain: The Competition Is Intrinsic

**Question:** v11 staged terrain and flat regressed. The hypothesis was that the
regression came from flat *leaving* the training distribution, so sampling a
terrain per episode — flat never absent — should buy breadth without forgetting.
Three seeds, 10M continuation from the matched v9 checkpoints, all four
evaluated terrains in the mix at the parameters the transfer suite uses.

**Answer: no. The hypothesis is refuted.** Flat was a quarter of every batch and
regressed anyway.

| terrain | v9 | v11 (staged) | v12 (mixed) |
|---|---|---|---|
| flat | 785 / 3% / 13.72 m | 712 / 22% / 13.76 m | 737 / 13% / 14.50 m |
| uneven | 174 / 98% / 1.79 m | 410 / 65% / 6.62 m | 274 / 87% / 4.08 m |
| obstacles | 116 / 100% / 1.63 m | 113 / 100% / 1.62 m | 119 / 100% / 1.61 m |
| push recovery | 451 / 100% / 7.29 m | 390 / 100% / 6.78 m | 455 / 100% / 8.12 m |

Gate v4 across the twelve terrain-seed cells: v9 3/12, v11 2/12, **v12 3/12** —
and in all three runs every pass is on flat. By the gate, v12 is not an
improvement on v9; it recovers the flat pass v11 lost and adds nothing new.

**The central negative result.** Flat fall rate went 3% (v9, flat-only) → 22%
(v11, flat absent) → 13% (v12, flat one quarter of every episode draw). Keeping
flat continuously in the distribution recovered part of the loss but did not
prevent it. The cost of competence on other terrain is paid out of flat
robustness whether the terrains are staged or interleaved, so the competition
between terrains is a property of the policy sharing one set of weights, not an
artifact of the training schedule. v11's lesson — stages compete rather than
compose — survives; the proposed remedy for it does not.

**Per-seed, because the pooled means hide the variance that matters.** Flat
falls: v9 (0%, 0%, 10%), v11 (15%, 10%, 40%), v12 (5%, 20%, 15%). Seed 21 alone
would have read as a clean fix at 5%; seed 22 at 20% is worse than its v11
counterpart. Uneven is wider still — v12 seeds reach 287, 348, and 187 steps,
the last barely above v9's 178. **A one-seed read of this experiment supports
the opposite conclusion from the three-seed read**, which is the whole reason
the three-seed protocol exists.

**Uneven improved over v9 but landed below v11** (274 vs 410 steps), as the
config predicted from the budget split: ~2.5M samples on uneven here against
v11's 5M. This is the one place the mixing did what it was supposed to, at the
rate the arithmetic implied. Push recovery is a wash within seed noise (455 vs
v9's 451), still 100% falls.

**Obstacles is unlearnable with this observation space, and that is now
measured rather than inferred.** Across v9, v11 and v12 — nine checkpoints,
three configs, two training distributions, including one that trained on
obstacles directly for ~2.5M steps — displacement is 1.58–1.65 m and fall rate
is 100% in every single cell. Seed 21's twenty episodes gave 1.62 ± 0.05 m: a
5 cm spread, meaning every episode dies in the same place. The mechanism is not
subtle. `_build_terrain` places boxes 10 cm tall spanning y ∈ [−0.55, 0.55], so
they cannot be stepped around; measured foot clearance is 23.7 mm, so they
cannot be stepped over. The v2 observation has **no exteroception** — z, quat,
linear and angular velocity, joint positions and velocities, mass and friction
scales, foot contacts — so the policy cannot perceive an obstacle before
striking it. The only strategy available to a blind policy is to lift every
foot above 10 cm on every step of every terrain, which the flight and torque
penalties charge against on the flat episodes that make up a quarter of
training. Training pushes away from the only reachable solution.

**Consequence for the roadmap: obstacles is not a tuning target and must stop
being treated as one.** It needs terrain sensing in the observation (a height
sample ahead of the stance foot would be the cheapest form and is checkpoint-
incompatible, like `include_previous_action`), or an obstacle height a blind
stepping gait can clear. Continuing to include it in a transfer suite as though
more training could move it costs a quarter of every mixed-terrain budget for a
result that has not changed in nine checkpoints.

**Lesson, and it is the same shape as the gate-drift lesson above.** The
mixed-terrain plan was written to fix v11's forgetting and did partially fix it,
so the run reads as a success if you look only at the quantity it targeted.
Judged against the objective — a policy that clears the gate on terrain it could
not previously handle — it moved nothing: 3/12 before, 3/12 after, all on flat.
An intervention that improves its proximate metric while leaving the objective
untouched is a negative result, and recording it as a partial success would put
the next run back on the same road.

**Standing:** v9 remains the best flat result and the reference baseline. There
is no mixed-terrain policy worth promoting. The next question is capability, not
schedule: obstacles needs observation, and uneven needs either a longer
dedicated budget or an admission that flat robustness is the price.

**Artifacts:** `outputs/walker_reward_v12_mixed_terrain/seed_*/transfer_suite.json`.

## 2026-08-13 — Obstacle Ladder: The Cliff Is At 2–3 cm, And The Suite Could Not See It

**Question:** the v12 entry above concluded obstacles are unlearnable with the
v2 observation, arguing from clearance (23.7 mm foot lift against a 100 mm
wall). That was an argument, not a measurement — no lower obstacle had ever
been tested. Telemetry only, no training budget: six existing checkpoints (v9
and v12, seeds 21–23), seven obstacle heights, twenty stochastic episodes each.

**Fall rate by obstacle height:**

| checkpoint | 10 mm | 20 mm | 30 mm | 40 mm | 50 mm | 75 mm | 100 mm | clearance |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| v9 s21 | 25% | 50% | 100% | 100% | 100% | 100% | 100% | 20.9 mm |
| v9 s22 | 10% | 50% | 95% | 100% | 100% | 100% | 100% | 26.3 mm |
| v9 s23 | 45% | 90% | 100% | 100% | 100% | 100% | 100% | 25.6 mm |
| v12 s21 | 10% | 45% | 80% | 100% | 100% | 100% | 100% | 22.4 mm |
| v12 s22 | 25% | 60% | 90% | 100% | 100% | 100% | 100% | 25.1 mm |
| v12 s23 | 30% | 70% | 95% | 100% | 100% | 100% | 100% | 26.3 mm |

**Correction to the v12 entry.** "Obstacles are unlearnable with this
observation space" is too broad. Every checkpoint traverses 1 cm obstacles
(10–45% falls, 550–740 steps) and roughly half-clears 2 cm. The cliff is
between 2 and 3 cm and everything saturates from 4 cm up at ~115 steps and
1.60 m — the "walks into the first wall" floor. Obstacles are unlearnable
*above roughly the policy's own foot clearance*; 10 cm was simply 4× past it.

**The finding that changes the roadmap: the transfer suite could not see real
progress.** v12 improved 3 cm survival from 176 to 266 mean steps (+51%) and
3 cm falls from 98% to 88%, and improved at 1 cm and 2 cm as well. Its 10 cm
number moved 116 → 119 steps. The suite probes obstacles at exactly one height,
10 cm, which is deep inside the saturated floor, so it reported "unchanged" for
a policy that had measurably learned something. **Both v11's and v12's "zero
transfer to obstacles" were partly instrument artifacts.** Fixed the same day:
`evaluate_walker_transfer_suite` now also probes 2 cm and 3 cm, with the 10 cm
entry retained unchanged so the v9/v11/v12 series stays comparable, and a test
in `tests/test_evaluation_workers.py` fails if every obstacle height sits above
3 cm.

**Clearance is necessary but not sufficient, and the seed ordering proves it.**
The cliff coincides with the 21–26 mm clearance band at the population level,
but clearance does not rank the seeds: v9 s23 has above-average clearance
(25.6 mm) and the worst obstacle performance (90% falls at 2 cm), while v9 s21
at 20.9 mm gets 50%. Mean swing height is not the whole mechanism — a blind
policy also cannot phase-align its swing to an obstacle it cannot perceive, so
whether the foot is rising or falling on arrival is luck. Do not model this as
a single clearance threshold.

**Consequence: exteroception is demoted, not promoted.** The v12 entry proposed
adding a terrain height sample as the next capability change. The ladder argues
against doing that first — seeing a 10 cm wall does not help a foot that lifts
2.2 cm, and the policy already traverses obstacles at heights it can physically
clear without seeing them at all. The binding constraint is swing height, which
is reward and actuation rather than observation, and far cheaper to test than a
checkpoint-incompatible observation change.

**The open puzzle for the next experiment.** `bilateral_clearance_target` is
already **0.05 m** at weight 8.0, and has been since v9. The reward has been
asking for 5 cm of clearance the whole time and the policy delivers 21–26 mm —
under half. Before adding weight, the question is why the existing target is
not reached: whether the term saturates, is outcompeted by the flight and
torque penalties, or is measuring something other than the height that matters
for obstacle traversal. That is another telemetry question, not a training run.

**Artifacts:** `scratchpad/obstacle_ladder.json` (disposable; the table above is
the record).

## 2026-11-14 — Environment Audit: Three Terrain Defects, v11/v12 Conclusions Reopened

**Source:** `reviews/code_review_2026-11-14.md`. No training. This entry records
instrument defects, not a learning result.

**What was wrong with the environment every terrain result since v9 ran on:**

| Defect | Measured effect | Fixed in |
|---|---|---|
| Push applied at the world origin (`WORLD_FRAME`, `posObj=[0,0,0]`) | A yaw kick that grew with distance walked: +0.007 rad/s at x=0, 1.17 at 2 m, 4.54 at 5 m, 11.4 at 10 m. Lateral velocity change ~0.01 m/s, because the force lasted one 1/240 s tick. | `d8a63c1` |
| "Uneven" slabs alternated ±2.5 cm around z=0 | Two of five slabs were buried; the terrain was three 2.5 cm platforms, i.e. a 2.5 cm step-edge test sitting on the 2–3 cm obstacle cliff measured above. | `d8a63c1` |
| All terrain ended at x ≈ 3.6 m, at fixed positions | v9 walks ~13.7 m per episode, so roughly three quarters of a "terrain" episode was flat ground, and the layout was memorisable through the gait clock. | `d8a63c1` |
| Foot clearance measured at the link COM | The COM sits 4 cm ahead of the ankle, mid-height in the foot box; a toe-down foot reports 2.5–3.7 cm more clearance than its sole has. | `gait.clearance_point: sole` added in `d8a63c1` |

After the fix, one 180 N push for the new default 0.1 s gives −0.49 m/s lateral
and −0.385 rad/s yaw at x = 0, 2, 5 and 10 m alike. Uneven is a smooth
heightfield in [0, height] from x = 0.6 to 25.6 m; obstacles tile the same
span with ±0.3 m spacing jitter; layouts are redrawn every episode.

**What this does to earlier conclusions.**

- *Push recovery 100% falls for every checkpoint* (2026-08-02 onward): at least
  partly the yaw-torque bug. Pushes fired every 120 steps from step 60; the
  recorded falls at 390–455 steps and 7–8 m line up with the push at step 420,
  where the kick was ~7 rad/s on a robot with no yaw actuator. Inference, not
  re-measured. **Status: unproven, pending re-evaluation.**
- *v11 "specialisation, not generalisation"* and *v12 "the competition is
  intrinsic"*: both trained and evaluated on the defective uneven and push
  terrains, and on terrain that covered a quarter of each episode. The
  "terrain types compete rather than compose" reading may be about 2.5 cm step
  height rather than terrain type. **Status: reopened, not refuted, pending
  re-evaluation.**
- *The 2026-08-13 clearance puzzle* (5 cm target, 21–26 mm delivered): the COM
  metric is a candidate explanation. Measuring it needs only an eval with
  `gait.clearance_point: sole` on the same checkpoints.

**Not re-measured in this session.** The v9/v11/v12 checkpoints are not present
under `outputs/` in this checkout (it is gitignored and disposable), so the
transfer suite was not re-run. The next step is that re-run, now 100 episodes
per terrain with Wilson intervals on fall rates, plus the sole-clearance
comparison, on those checkpoints or on retrained ones. Transfer-suite numbers
from before 2026-11-14 are not comparable with numbers after it.

**Methodology changes landed alongside** (`2cbaffa`): multi-seed reports sample
sd, median, IQM and a bootstrap 95% CI on return and every behaviour metric,
and warns below five seeds; best-model evaluation uses fixed, strided episode
seeds; `training.net_arch`, `target_kl` and `normalize_reward` are now
configurable so capacity can be tested rather than assumed.

## 2026-11-16 — Generalisation Re-run On The Fixed Terrain (pre-registration)

**Written before any run below existed.** Results are appended in a later entry;
this one fixes the hypotheses and the refutation criteria so they cannot be
chosen after the data.

**Code:** `7e2bb65` plus a `multi-seed --resume` change (per-seed `{seed}`
checkpoint template, needed because v11/v12 continue from each v9 seed). Terrain
fixes are in `d8a63c1`. **Machine:** i9-10900K, 10 cores / 20 threads (not the
24 cores `AGENTS.md` assumes); measured 300k steps in 72 s at `num_envs: 24` and
70 s at 18, i.e. ~4,200 fps and CPU-saturated either way. **Parallelism:** seeds
run sequentially, `num_envs: 24`, `device: cpu`, `OMP_NUM_THREADS=1
MKL_NUM_THREADS=1`. **Seeds:** 21–25 for every arm (seed-matched continuation).
Configs are the committed `walker_reward_v9_flight_cost`,
`walker_reward_v11_uneven_terrain`, `walker_reward_v12_mixed_terrain`, unchanged
unless a later entry says otherwise.

**Estimate:** v9 ~40 min/seed (3.4 h), v11 ~1.7 h, v12 ~3.4 h, plus ~2 h of
evaluation; ~10 h total.

**Hypotheses and refutation criteria** (fall rates from the 100-episode transfer
suite with Wilson 95% intervals; "improves" means the seed's interval lies
entirely below v9's for the same seed):

- **H-sole.** The COM clearance metric overstates foot clearance. *Refuted if*
  the mean sole-minus-COM clearance gap across the 5 v9 seeds is under 5 mm.
- **H-v11 (old conclusion: specialisation, not generalisation).** v11 improves
  its training terrain (uneven) but not obstacles or push recovery, and flat
  does not improve. *Stands if* uneven improves in ≥4/5 seeds while obstacles
  (2 cm, 3 cm) and push improve in ≤1/5. *Refuted if* obstacles or push improve
  in ≥3/5 seeds. Anything between is inconclusive.
- **H-v12 (old conclusion: mixed terrain refuted).** Per-episode mixed training
  does not yield a policy that is good everywhere. *Refuted-as-refuted (i.e. mixed
  terrain works) if* in ≥3/5 seeds flat fall rate is within 10 points of v9 and
  uneven and push both improve over v9. *Stands if* ≤1/5 seeds meet that.
  Between is inconclusive.
- **Push recovery.** The old 100%-fall result was caused by the push bug.
  *Refuted if* v9 still falls on ≥95% of push episodes in ≥4/5 seeds.

Claims need all 5 seeds; any seed that fails is reported and blocks the claim.

## 2026-11-18 — Generalisation Re-run On The Fixed Terrain (results)

Scores the 2026-11-16 pre-registration above against the reports it produced
(`outputs/_reports/{v9_transfer_com,v9_transfer_sole,v11_transfer,v12_transfer}.json`;
5 seeds 21–25, 100 stochastic episodes per terrain, Wilson 95% intervals).
Criteria were applied exactly as written; "improves" = the seed's interval lies
entirely below v9's. These numbers are on the rebuilt terrain and are **not
comparable** with the 2026-08 tables. No training was run for this entry; it is
analysis of existing reports.

**Fall rate by seed (21–25), stochastic:**

| terrain | v9 | v11 | v12 |
|---|---|---|---|
| flat | 1, 3, 13, 12, 2 | 2, 9, 21, 5, 10 | 26, 21, 21, 18, 3 |
| uneven (2.5 cm) | 63, 58, 67, 54, 59 | 4, 6, 13, 8, 15 | 28, 45, 43, 48, 19 |
| obstacles 2 cm | 99, 97, 100, 100, 100 | 80, 77, 91, 88, 95 | 99, 89, 97, 99, 97 |
| obstacles 3 cm | 100 ×5 | 99, 99, 100, 100, 99 | 100, 99, 100, 100, 100 |
| obstacles 10 cm | 100 ×5 | 100 ×5 | 100 ×5 |
| push recovery | 49, 65, 65, 74, 75 | 57, 70, 69, 71, 63 | 65, 55, 72, 48, 36 |

**Verdicts:**

- **H-sole: refuted.** Mean sole-minus-COM clearance gap on v9 is **1.8 mm**
  (per seed 3.4, 3.9, −0.1, 0.1, 2.0; criterion <5 mm). The COM metric does
  *not* explain the 5 cm target / 21–26 mm delivered puzzle; the policy really
  lifts about 2.5 cm. The "NEXT" telemetry item (why the clearance term is not
  reached) therefore stays open and is not a measurement artifact.
- **H-v11 (specialisation): refuted.** Uneven improved in 5/5 seeds (v9 ~60%
  falls → 4–15%), and flat did not significantly regress (intervals overlap v9
  in every seed — the old "3%→22%" forgetting claim does not reproduce).
  But 2 cm obstacles improved in **4/5** seeds (seed 25, 95 vs 100, overlaps),
  crossing the ≥3/5 refutation line, so v11 is not pure specialisation: it
  transfers to *low* obstacles. 3 cm, 10 cm and push did not improve (push is
  numerically worse in 4/5 seeds). Reading: a gait learned for 2.5 cm
  undulation also clears ~2 cm steps and nothing higher.
- **H-v12 (mixed terrain refuted): stands, narrowly.** Seeds meeting all three
  conditions (flat within 10 pts, uneven improves, push improves): **only seed
  25** (1/5; seed 23 fails push, seed 24 fails uneven, seeds 21–22 fail flat
  by 25 and 18 points). Criterion for "stands" is ≤1/5. Flat regressed in 4/5
  seeds (+18 to +25 pts in three). Mixed training is also **worse than plain
  v11 on uneven** (19–48% vs 4–15% falls) while giving up flat. The seed-25
  result alone would read as success — the five-seed read is the finding.
- **Push recovery: the old 100% was the bug.** v9 push falls are 49–75%
  (criterion ≥95% in ≥4/5 seeds: refuted); per-push recovery is 98.6–100%.
  Push recovery is now an open, measurable gap, not a wall.
- **10 cm obstacles: 100% falls in all 15 policies** (118/117/116 steps) —
  unchanged, the constant it was before the rebuild.

**Decision.** Mixed terrain (v12) stays rejected; v11-style single-terrain
continuation is the better lever and its limits are now measured (≈2 cm).
Do not continue v12. Next: swing-height telemetry/reward (clearance is real
~25 mm, obstacles cliff is at 2–3 cm), and decide whether push recovery
(49–75% falls) is the next target.

**Not done:** held-out seeds, the `net_arch` capacity comparison, and visual
review of v11/v12. Statistics are per-seed interval comparisons, not a pooled
test.

## 2026-11-18 — Why The 5 cm Clearance Target Is Not Reached (telemetry only)

**Question** (open since 2026-08-13): `bilateral_clearance_target: 0.05` at
weight 8.0 has been in the reward since v9; the policy delivers ~25 mm. No
training was run. Script: `scripts/walker_clearance_binding.py`; 20 stochastic
flat episodes per v9 seed 21–25 (~4,950 swing events); output
`outputs/_reports/v9_clearance_binding.json`. H-sole is already refuted (sole vs
COM gap 1.8 mm), so the shortfall is real lift.

**Findings** (per seed, 21–25):

- **The target is out of reach, not nearly met.** Only 0–1.5% of individual
  swings reach 50 mm; per-swing medians are 19–35 mm.
- **The reward is `min(left, right)`, so the weaker leg binds.** Mean paired
  swing clearance 22.9–31.2 mm vs paired minimum 17.6–25.2 mm: the min discards
  **4.0–6.0 mm** every cycle (matches the reward-implied 17.6–24.5 mm). Per-side
  medians differ by up to 7 mm (s21 25.7 right / 18.9 left; s23 34.8 / 28.4).
  The stronger leg of a pair earns **zero** marginal reward from lifting
  higher, and the weaker leg's payoff is all the term can pay.
- **Lift costs swing time.** Clearance and swing duration correlate
  (r = 0.35–0.67); each extra 10 mm costs **1.6–2.8 extra swing steps**.
- **Back-of-envelope price (assumptions, not measured):** the clearance reward
  is held ~31 steps (one leg's cycle), so +10 mm on the binding leg pays about
  8 × 0.010 × 31 ≈ **2.5 reward**; if every extra swing step were flight it
  costs 1.6–2.8 at `flight_penalty_weight: 1.0`. Binding leg: roughly
  break-even, which is where the policy sits. Non-binding leg: pays nothing,
  costs the same. Fraction of extra swing time that is actually flight was
  **not measured**; if it is well under 1, lift is net-profitable and something
  else (stability/slip) is the limit.

**Conclusion.** Two compounding reasons, both reward-structure rather than
actuation: the `min` removes the incentive on the stronger leg, and the binding
leg's marginal gain is about equal to its airtime cost. Raising the weight
alone would mainly lift the weaker leg and would still be capped near the
break-even; the 5 cm target is not a reachable fixed point under this
structure. Consistent with 2026-08-02: reward scalars redistribute rather than
break the coupling.

**Not tested / candidate (do not run without pre-registration):** replace the
min with the mean (or a per-leg term) so both legs are paid for lift, with the
flight penalty held fixed; refute if obstacle 2–3 cm fall rates do not drop in
≥3/5 seeds or flat falls rise >10 points. First measure the flight share of the
extra swing steps. Single-terrain only; v9 flat checkpoints, 5 seeds, ~40 min
per seed to train.

## 2026-11-18 — v13 Mean-Of-Legs Clearance (pre-registration)

**Status (2026-11-18): not run — Step 0 gate failed** (flight share
0.003–0.072 < 0.3; see the Step 0 entry below).

**Written before any v13 code, config or run exists.** Results go in a later
entry; hypotheses, intervention and refutation criteria are fixed here.

**Motivation:** the entry above. The v9 clearance reward is
`min(left, right)`, which discards 4–6 mm per cycle and pays the stronger leg
nothing for lifting higher; the binding leg's lift is roughly break-even with
airtime cost.

**Step 0 — measure before training (telemetry, no training).** On the five v9
final checkpoints, measure the share of each swing's extra steps that are
actual flight (both feet airborne), regressed on clearance. *Gate:* if the
flight share of the extra swing steps is **< 0.3**, the break-even premise
fails (lift is cheap, so something other than airtime limits it); v13 is then
**not run** and the entry is revised, not the criteria bent.

**Single intervention (if Step 0 passes).** A new zero-default reward option
`bilateral_clearance_mode: min | mean` (default `min`, so every existing
config and checkpoint is unchanged). `walker_reward_v13_mean_clearance` is a
copy of `walker_reward_v9_flight_cost` with `mode: mean` and nothing else:
weight 8.0, target 0.05, flight penalty 1.0, all gates unchanged. From
scratch, 10M steps, seeds 21–25 (seed-matched to v9), `num_envs: 24`,
`device: cpu`, `OMP_NUM_THREADS=1 MKL_NUM_THREADS=1`. ~40 min/seed, ~3.4 h
training plus the 100-episode transfer suite and
`scripts/walker_clearance_binding.py`. The mean also raises the paid total at a
given lift, so this is a *reward-economics* change with a confound that cannot
be removed without a second arm; interpret it as "pay both legs" not "remove
the min in isolation".

**Hypotheses and refutation criteria** (per seed vs the same v9 seed;
"improves" = fall-rate Wilson 95% interval lies entirely below v9's; claims
need all 5 seeds reported, any failing seed blocks the claim):

- **H-lift.** Mean per-swing clearance (binding script, flat stochastic) rises
  ≥3 mm in ≥4/5 seeds. *Refuted if* <3/5 seeds rise ≥3 mm. Between =
  inconclusive. (3 mm is below the 4–6 mm min penalty, so a pure removal of the
  min effect would clear it.)
- **H-obstacle.** Lift transfers to low obstacles: 2 cm **or** 3 cm fall rate
  improves in ≥3/5 seeds. *Refuted if* ≤1/5 seeds improve on both. 10 cm is
  reported but not scored (100% falls for all 15 prior policies).
- **H-cost (no regression).** Flat fall rate within 10 points of v9 in ≥4/5
  seeds, and the number of seeds passing gate v4 (13/13 on flat) is not lower
  than v9's on the same seeds (read from v9's evaluation before the run).
  *Refuted if* either fails; a lift paid for with flat stability is a loss.
- **H-uneven/push (secondary, reported not gating).** Uneven and push-recovery
  fall rates vs v9.

**Decision rule.** Adopt v13 only if H-lift holds, at least one of H-obstacle
holds, and H-cost is not refuted. If H-lift holds but H-obstacle is refuted,
the reading is that ~25–30 mm is not enough: record it, and obstacles need the
exteroception route after all. If H-lift is refuted, the reward economics
(not the min) cap the lift; do not raise the weight as a follow-up without a
new measured mechanism.

**Out of scope:** weight changes, flight-penalty changes, curricula, held-out
seeds. Any of these confounds the single intervention.

## 2026-11-18 — v13 Step 0: Flight Share Of Extra Swing Steps (gate fails; v13 not run)

**Gate (from the pre-registration above):** if the flight share of the extra
swing steps is < 0.3, the break-even premise fails and v13 is not run. No
training was run. Script: `scripts/walker_clearance_binding.py` (extended to
count flight steps, both feet off by raw contact, inside each swing's window
from raw lift-off to confirmed touchdown); same protocol as the binding
telemetry: 20 stochastic flat episodes per v9 seed 21–25, 5,013 swings.
Output `outputs/_reports/v9_flight_share.json`. Flight share = slope of flight
steps on clearance ÷ slope of swing steps on clearance; 95% interval is a
1,000-sample bootstrap over episodes. The rollouts are seeded and reproduce the
binding entry's per-seed numbers exactly (min penalty, steps per 10 mm), so this
is the same set of swings. Window alignment was checked on seed 21: the
swinging foot is in contact on the step before every window, off on its first
step, and down at touchdown; raw-contact flight agrees with the reward's
`flight` component on 100% of steps.

| seed | flight share (95% CI) | extra swing steps / 10 mm | extra flight steps / 10 mm | flight share of all swing steps |
|---|---|---|---|---|
| 21 | 0.062 (−0.017, 0.123) | 1.63 | 0.102 | 0.206 |
| 22 | 0.021 (−0.018, 0.062) | 2.63 | 0.055 | 0.204 |
| 23 | 0.072 (0.032, 0.118) | 2.43 | 0.174 | 0.216 |
| 24 | 0.064 (0.023, 0.106) | 2.79 | 0.178 | 0.227 |
| 25 | 0.003 (−0.072, 0.064) | 2.10 | 0.006 | 0.188 |

**Verdict: gate fails in 5/5 seeds.** Flight share is 0.003–0.072, and no
seed's upper bound reaches 0.13, against a 0.3 threshold. About a fifth of all
swing steps are flight, but the *extra* steps that come with a higher lift are
almost all single support: the stance foot stays down. At
`flight_penalty_weight: 1.0`, +10 mm costs at most 0.18 reward in flight
penalty, against the back-of-envelope ~2.5 it earns on the binding leg. That is
an order of magnitude short of break-even.

**What this refutes.** The second half of the binding entry's conclusion,
"the binding leg's marginal gain is about equal to its airtime cost", is
**refuted**. That cost was the assumption flagged there as unmeasured, and it is
small. The first half stands: the reward is `min(left, right)`, it discards
4–6 mm per cycle, and the stronger leg is paid nothing. But since lift is cheap
on the binding leg as well and the binding leg still stops at ~18–25 mm,
something other than flight cost holds it there. Per the pre-registration,
**v13 is not run** and the criteria are not adjusted. "Pay both legs" rested on
the break-even premise and has no measured mechanism left.

**Not measured; candidates for what limits lift:** the longer single support
that lift costs (stability/fall risk, which the reward cannot see directly), and
the other per-step terms charged over that window (velocity tracking, torque,
action rate, slip, cadence/touchdown gates). The direct test is the same
per-swing regression applied to every reward component summed over the swing
window: whichever components fall with clearance pay for the lift. Do this
before pre-registering any new clearance intervention.

## 2026-11-18 — What Pays For Swing Lift? (per-component telemetry; nothing does)

**Question** (left open by the Step 0 entry above): flight does not make lift
expensive, so which reward term does? No training was run. Script:
`scripts/walker_lift_cost.py`; same rollouts as the two entries above (20
stochastic flat episodes per v9 seed 21–25, 5,013 swings, seeded and
reproducible). Output `outputs/_reports/v9_lift_cost.json`.

**Method.** For each swing and each reward component, the *excess* is the sum
over a window minus (window length × that episode's mean per-step value), i.e.
what the swing earned or cost relative to spending the same time at the
episode's average. Two windows: the swing itself (raw lift-off to confirmed
touchdown) and swing + 30 steps (0.5 s; adds the landing and the
bilateral-clearance payoff, which only updates at touchdown). The excess is
regressed on clearance **within episodes** (both demeaned per episode), per
10 mm, with a 1,000-sample bootstrap 95% interval over episodes. Also the
change in probability of a fall within 60 steps of touchdown.

**Results, per 10 mm of lift (seeds 21–25; * = interval excludes 0):**

| component | swing window | swing + 0.5 s |
|---|---|---|
| **TOTAL** | +0.21\*, +0.66\*, +0.47\*, +0.57\*, +0.83\* | **+1.36\*, +2.59\*, +2.23\*, +1.86\*, +2.46\*** |
| bilateral_clearance | +0.02, +0.09\*, +0.09\*, +0.10\*, +0.21\* | +0.90\*, +1.52\*, +1.27\*, +1.13\*, +1.55\* |
| flight | +0.21\*, +0.45\*, +0.30\*, +0.39\*, +0.34\* | +0.22\*, +0.52\*, +0.39\*, +0.37\*, +0.43\* |
| phase_contact | +0.02, +0.07\*, −0.01, +0.01, +0.12\* | +0.11\*, +0.20\*, +0.22\*, +0.09\*, +0.23\* |
| gait_symmetry | +0.04\* … +0.13\* (5/5) | +0.11\* … +0.26\* (5/5) |
| touchdown_rate | ~0 | +0.08\* … +0.11\* (5/5) |
| velocity | +0.01\* … +0.11\* (5/5) | +0.01\* … +0.11\* (5/5) |
| stance_slip | −0.04\* … −0.06\* (5/5) | −0.01 … −0.04 (0/5 significant) |
| orientation | −0.13\* (s23 only) | none significant |
| phase_double_support | −0.01 … +0.06 | −0.01 … −0.06 (3/5 significant) |
| action, action_rate | ±0.01–0.04 | ±0.01–0.04 |

Falls after a touchdown: 0, 2, 14, 0, 3 (19 in total). The fall-probability
slope is 0.000 to +0.001 per 10 mm (s23: −0.006, interval spans 0). There is no
sign that higher swings precede falls, but with 19 falls the test has little
power.

**Findings.**

- **No reward term charges for lift.** Every component that is significant in
  ≥4/5 seeds over the full window is *positive*. The only consistent cost is
  stance slip during the swing (−0.04 to −0.06), and it washes out by 0.5 s
  after touchdown. A higher-lift swing earns +1.4 to +2.6 more total reward
  per 10 mm in 5/5 seeds.
- **Flight is a gain, not a cost, once timing is accounted for.** Against the
  episode's mean rate, higher-lift swings have *less* flight per step, so the
  flight penalty's excess is positive (+0.22 to +0.52). That fits Step 0: the
  extra time a higher swing takes is single support.
- **The measured clearance payoff is +0.9 to +1.55 per 10 mm** within 0.5 s of
  touchdown. That is the same order as the binding entry's ~2.5 estimate,
  which assumed a longer holding window.

**Reading.** As far as the reward can see, lift is profitable at the margin, in
every seed, and the policy still stops at ~18–25 mm. The cap is therefore
**not reward economics**. Neither the min (pays the stronger leg nothing) nor
the weight is binding in the way the previous two entries assumed. This
refutes the last remaining premise for "pay more for clearance" (v13, or a
higher weight). Neither has a measured mechanism left.

**Caveat (why this is not the final word).** This is observational. Within an
episode, swings may lift higher precisely in good states (balanced, on pace),
and then the positive slopes measure state quality, not what lift causes. The
real price of lift could be one the policy pays only in states where it does
*not* lift: falling, which the reward sees only as termination. The candidates
left are (a) that hidden state-dependent stability cost, (b) optimisation:
PPO settled in a local optimum and reward gradients this weak do not move it,
and (c) actuation/kinematics in swing.

**Next (telemetry, no training): an intervention, not a correlation.** On the
v9 checkpoints, add a fixed hip/knee-flexion action offset during swing (a few
sizes, both legs), then measure the clearance delivered, the reward excess and
the fall rate. If forced lift costs no falls and earns reward, the cap is
optimisation (b). If it costs falls, the reward is mispricing stability (a). If
the offset cannot raise clearance, the limit is (c). Pre-register before any
training intervention that follows from it.

## 2026-11-18 — Forced Swing Lift (pre-registration of reading rules)

**Written before the full run.** The only data seen so far is a 3-episode
smoke test on seed 21: doses 0 / 0.4 / 0.8 gave 22.1 / 26.6 / 27.7 mm
clearance, return differences of 0 / −41 / −1236, and 0 / 0 / 3 falls.

**Intervention** (telemetry, no training; `scripts/walker_forced_lift.py`).
On the v9 final checkpoints (seeds 21–25), for the first 8 control steps after
each raw lift-off of a foot, add `dose × (hip −0.6, knee +1.0)` to that leg's
normalized actions. That is hip and knee flexion; at this ratio the foot rises
with little fore-aft shift, checked kinematically. The policy stays in the
loop. Doses 0, 0.2, 0.3, 0.4, 0.5, 0.6, 0.8 (1 unit = 0.6 rad of PD target).
40 stochastic flat episodes per dose, with the same episode seeds at every dose
(paired with dose 0).

**Reading rules.** Per seed, the *test dose* is the lowest dose that raises
mean swing clearance by ≥ 3 mm over dose 0 (the H-lift threshold from the v13
pre-registration).
- **(c) Lift cannot be forced:** no dose reaches +3 mm in ≥ 3/5 seeds.
- **(a) Lift is genuinely costly:** at the test dose, the paired return
  difference's 95% interval lies entirely below 0, *or* the fall-rate Wilson
  interval lies entirely above dose 0's, in ≥ 3/5 seeds.
- **(b) Lift is affordable (optimisation limit):** at the test dose, the return
  interval reaches 0 or above and the fall interval is not above dose 0's, in
  ≥ 3/5 seeds.
- Otherwise: mixed, recorded as inconclusive.

**Caveat fixed in advance.** An open-loop flexion pulse is a crude way to lift.
A cost under (a) shows that *this* forced lift is costly to a policy that did
not plan for it, not that a policy trained to lift would pay the same. A
result under (b), by contrast, is strong evidence, because even a naive lift
would then be affordable.

## 2026-11-18 — Forced Swing Lift: Result ((a) holds, 3/5; lift barely moves)

Scored against the reading rules in the pre-registration above, exactly as
written. Output `outputs/_reports/forced_lift/seed_{21..25}.json`; 40 paired
stochastic flat episodes per dose, ~1,000–2,000 swings per cell. No training.

**Clearance gain over dose 0 (mm) and falls / 40:**

| dose | s21 | s22 | s23 | s24 | s25 |
|---|---|---|---|---|---|
| 0 (base mm) | 22.0, 2 | 27.6, 2 | 29.7, 6 | 25.1, 2 | 23.9, 2 |
| 0.2 | +1.9, 2 | +1.7, 6 | +1.7, 7 | +0.8, **14** | +1.9, 3 |
| 0.3 | +2.4, 4 | +1.8, 5 | +2.3, 10 | +1.6, **19** | +2.2, 2 |
| 0.4 | +2.7, **16** | +2.6, 9 | +2.6, 13 | +1.5, **19** | **+3.5**, 10 |
| 0.5 | +2.5, **17** | +1.9, 11 | +2.1, **23** | +1.6, **25** | +4.2, **13** |
| 0.6 | **+3.7**, **19** | +1.2, **17** | +2.4, **22** | +0.7, **23** | +4.5, **20** |
| 0.8 | +3.8, **32** | +0.0, **35** | +2.7, **35** | **+4.2**, **38** | +4.6, **36** |

Bold falls: Wilson interval entirely above dose 0's. Bold clearance: the seed's
test dose (lowest dose with ≥ +3 mm). Paired return difference at the test
dose: s21 −371 (−485, −256), s24 −1149 (−1282, −993), s25 −285 (−468, −115).

**Verdict by the rules:**

- **(a) Lift is costly: holds, exactly 3/5** (s21, s24, s25: the return
  interval is entirely below 0 at the test dose; s21 and s24 also have the fall
  interval entirely above dose 0's).
- **(c) Lift cannot be forced: not met, 2/5** (s22 and s23 never reach +3 mm;
  maxima +2.6 and +2.7).
- **(b) Lift is affordable: 0/5.** No seed lifts +3 mm without losing return.

**What it means.**

- **The observational result was confounded.** The lift-cost entry found
  higher swings co-vary with +1.4 to +2.6 reward per 10 mm. Forcing lift does
  the opposite: return falls by hundreds per episode, almost entirely through
  falls (mean episode length drops from ~780 steps to 636, 170 and 648 at the s21, s24 and s25 test doses).
  Within an episode, the policy lifts higher in good states. Lift does not make
  the states good.
- **The cost arrives before the lift does.** s24 goes from 2 to 14 falls at
  dose 0.2 for +0.8 mm, and in every seed the fall rate climbs faster than
  clearance. The cap behaves like a stability limit of these policies: they
  cannot absorb a perturbation to the swing leg, whether or not it produces
  lift.
- **Lift is hard to force at all.** A dose of 0.4 (0.24 rad knee + 0.14 rad hip
  PD target, ~9 mm kinematically if tracked) delivers only +1.5 to +3.5 mm.
  Clearance saturates at +2–5 mm while falls go to 80–95%. Close to (c), and
  not ruled out as a contributor: 2/5 seeds cannot reach +3 mm.
- **Cumulative reading of the three 2026-11-18 telemetry entries:** the ~25 mm
  cap is not reward economics (Step 0: flight is cheap; lift-cost: no term
  charges for it) and not something a fixed policy can be pushed past. It is
  coupled to the policy's balance. A reward change that pays for clearance (v13,
  a higher weight) has no measured mechanism. More lift would have to be
  *learned together with* the balance that supports it.

**Not separated (the pre-registered caveat applies):**

- The pulse is open loop, and v9 never saw it. (a) shows that *this* lift is
  costly to *these* policies, not that a policy trained to lift would pay the
  same.
- Why a 0.24 rad knee command yields so little lift: PD tracking lag within the
  8-step pulse, or the policy counter-steering. Logging commanded vs actual
  joint angles during the pulse would split them.
- 40 episodes per cell: the fall intervals are wide (±15 points).

**Decision.** Close the clearance-reward line: do not pre-register v13 or a
clearance-weight change. Obstacle performance above ~2 cm needs either a
training intervention that builds lift and balance together (e.g. a
terrain/obstacle curriculum, which is out of scope for a reward tweak and needs
its own pre-registration), or the exteroception route. The STATUS question of
whether push recovery (49–75% falls) is the next target is now the open
decision. It may be related: both are balance under perturbation.

## 2026-11-20 — Single-push recovery screening (protocol, before full run)

**Question:** which push directions, strengths and foot-contact phases cause
v9 to fall, relative to the same episode without a push? No training.
**Hypothesis:** at 180 N, lateral pushes cause at least 10 percentage points
more paired excess falls than sagittal pushes in at least 3/5 policy seeds.
Failure to meet that rule refutes the hypothesis in this screening protocol.
Phase dependence is exploratory: report the full matrix, without selecting a
phase after looking at outcomes and calling it a confirmatory test.

**Exact configuration:** `scripts/walker_push_diagnostic.py --seed S
--episodes 20 --forces 60,120,180 --directions forward,backward,left,right
--phases right_support,left_support,double_support,flight --duration 0.1
--warmup 120 --search-end 240 --horizon 180 --out
outputs/_reports/push_diagnostic/seed_S`, S = 21,22,23,24,25.
The five existing v9 final checkpoints are evaluated on their original flat
configuration. Production `PushController.apply_tick` applies a world-axis
force at the moving torso COM on each of 24 physics ticks. Positive x is
forward, negative x backward, positive y left, negative y right; these are
world axes, with yaw recorded. Impulses are 6, 12 and 18 N s.

**Pairing and eligibility:** the unpushed reference supplies the first step
in [120,240) with each of four raw foot-contact states. Each eligible phase
gets all 12 direction/force conditions, followed for 180 steps (3 s). Missing
phases and falls before phase eligibility are recorded, not replaced. Every
trial starts in a fresh world, with environment and policy RNG seed
`100000 + 1000*S + episode_index` (indices 0–19). Before the push, its trace
must match the reference within 1e-9 or the run aborts. A smoke test exposed
that reusing a reset world does not satisfy this check; fresh worlds do.
No outcome rates from the smoke test have informed the hypothesis or grid.

**Outcomes:** fall within 3 s (primary), paired excess falls and return versus
the reference over that same window, time to fall, torso roll/pitch and angular
velocities, lateral/forward speeds, minimum height, flight fraction, contact
transitions, and trajectory samples at 0, .1, .25, .5, 1, 2 and 3 s. A fall
ends observation; absent late samples are censored, not zeros. Time-to-fall
medians are conditional on falling. Each force/direction/phase cell gets Wilson
intervals and paired episode-bootstrap intervals. Across-phase comparisons
average within episode first (phases are correlated), then compare seeds.
With 20 episodes this is screening, not a training acceptance test.

**Evidence:** each output directory has metadata (actual config, checkpoint
SHA256, code commit and dirty status, Python/library versions), raw episode
records, eligibility and summary JSON, and gzipped full trajectories. Essential
raw episode records including sampled trajectories and metadata will also be
retained under `docs/experiments/`; full-resolution trajectories in gitignored
`outputs/` are supplementary and rebuildable. Run the five seeds in parallel
on CPU with `OMP_NUM_THREADS=1 MKL_NUM_THREADS=1`; bootstrap RNG seed 0.
The script/protocol commit precedes the full run, and the run metadata records
its exact SHA. The protocol was added on parent `aacbc11`.

**Decision rule:** prioritize training on sagittal pushes only if there is a
reproducible deficit there (positive excess falls in at least 3/5 seeds at a
fixed strength). If the measurable gap is confined to lateral pushes, first
resolve whether that target is in scope for this robot's sagittal joints.
If isolated pushes rarely fail, diagnose accumulated/repeated perturbations
next; do not treat successful single-push survival as explaining the existing
49–75% repeated-push episode fall rate. Any training gets its own pre-registration
and flat-ground retention criterion.

**Interpretation boundary:** the 2026-11-18 flexion experiment established a
cost for those action pulses on existing policies. It did not establish that
balance alone caps natural clearance, nor identify state confounding as the
unique cause of the observational lift/reward association. Those explanations
remain hypotheses.

## 2026-11-20 — v14 Push-Recovery Continuation (pre-registration)

**Why this target.** On 2026-11-20 the owner chose push recovery as the next
target, settling the open STATUS decision left by the forced-lift result. The
gap being measured is **lateral**: the transfer suite pushes only along ±y (180 N
for 0.1 s at the torso COM, up to six pushes at steps 121, 241, …, 721 of 800).
The robot has no hip or ankle roll, so its only responses to a lateral push are
indirect: step timing, yaw, and passive foot width. This entry treats lateral
push recovery as in scope because the owner chose the target that metric
measures. If the owner rules lateral pushes out, v14 is withdrawn, not modified.
It complements the 2026-11-20 single-push screening protocol, which asks *which*
isolated pushes fail by direction, force and phase. This entry asks whether
*training under the production push schedule* fixes the repeated-push fall
rate. If the screening finds a sagittal deficit, sagittal push training is a
separate arm with its own pre-registration; it does not change v14.

**Existing evidence (already-recorded reports; no new data):**

- v9 falls in 49, 65, 65, 74 and 75% of push episodes, against 1, 3, 13, 12 and
  2% on flat (seeds 21–25, 100 stochastic episodes each).
- v11 (uneven continuation) did not help push: 57–71%. On its own terrain it
  cut falls from ~60% to 4–15% in 5/5 seeds. Training on the perturbation
  itself is the one lever that has worked here.
- Per-push survival for 30 steps is 98.6–100%, yet half to three quarters of
  episodes fall. So falls arrive more than 0.5 s after a push, or accumulate
  across pushes, and the 30-step metric cannot see them.
- Forced lift (2026-11-18): these policies also fail to absorb a perturbation to
  the swing leg.

**Smoke test (disclosed).** The v14 config builds and steps. Three stochastic
episodes of the v9 seed-21 policy in the v14 env: pushes landed at steps 121,
241, …, 721 as scheduled; two episodes survived all six, and one fell at step
219, 98 steps after its only push. No other v14-setup outcome data has been
seen.

**Step 0 (telemetry on v9, no training).** Run and recorded before v14 is
evaluated. It neither gates v14 nor changes its config; it fixes the mechanism
reading. Its script is committed before the run. 100 stochastic episodes per v9
seed, using the transfer-suite push spec and episode seeds. For each fall,
record: step, lag since the most recent push, that push's direction, the sign
of torso roll at the fall, and yaw change since reset. Only falls in complete
push cycles (steps 121–720) enter the lag test. Falls before the first push and
after step 720 are reported separately. Pooled over seeds, with 95%
episode-bootstrap intervals; per-seed values reported:

- **Acute:** the share of falls at lag ≤ 60 steps (1 s) has its interval
  entirely above 0.5 (what a constant hazard over the 120-step cycle gives)
  **and** the share falling toward the last push has its interval entirely
  above 0.5. Pushes knock the robot over within a second.
- **Acute, undirected:** timing as above, but the direction interval is not
  above 0.5.
- **Delayed/cumulative:** the lag-share interval is not above 0.5. Pushes leave a
  state (heading, lateral drift, a disrupted gait) that fails later.

**Single intervention.** `walker_reward_v14_push_continuation` (committed with
this entry) is `walker_reward_v11_uneven_terrain` with the terrain block
replaced by the transfer-suite push spec. The diff is the terrain block and the
experiment name; every reward, sim, termination and training value is
unchanged. Continue each v9 seed's `final_model.zip` for 5M steps, seeds 21–25,
seed-matched, with `num_envs: 24`, `device: cpu` and `OMP_NUM_THREADS=1
MKL_NUM_THREADS=1`, via `multi-seed --resume
outputs/walker_reward_v9_flight_cost/seed_{seed}/checkpoints/final_model.zip`.
Budget as v11: ~1.7 h training, ~3 h with evaluation.

**Evaluation.** 100 stochastic episodes per condition with Wilson 95%
intervals; v9 and v14 on the same episode seeds:

- The transfer suite: flat, uneven, obstacles 2/3/10 cm, push 180 N.
- Two held-out push conditions, never trained on. **P-strong:** 240 N on the
  same schedule. **P-timing:** 180 N every 90 steps from step 90 (first push at
  91). The option or script for these is committed before evaluation.
- Forced lift: `scripts/walker_forced_lift.py --episodes 100 --doses 0,0.4` on
  v9 and v14. The 40-episode 2026-11-18 numbers are not reused.

**Hypotheses** (per seed vs the same v9 seed; "improves" means v14's fall-rate
Wilson interval lies entirely below v9's; all five seeds reported, and a
failing seed blocks a claim):

- **H-push (primary).** Push (180 N) falls improve in ≥4/5 seeds. *Refuted if*
  ≤1/5. Otherwise inconclusive.
- **H-general.** Holds if P-strong and P-timing both improve in ≥3/5 seeds.
  *Refuted if* either improves in ≤1/5. Otherwise inconclusive. This separates
  learning balance from learning the push schedule.
- **H-cost (flat retention).** Flat falls stay within 10 points of v9 in ≥4/5
  seeds, and flat forward displacement is no more than 10% below v9's in ≥4/5
  seeds. *Refuted if* either fails.
- **H-balance (secondary, scored).** Forced-lift falls at dose 0.4 improve in
  ≥3/5 seeds. *Refuted if* ≤1/5. This tests whether push training also buys
  tolerance of a swing-leg perturbation, the balance that capped lift on
  2026-11-18. Clearance at dose 0 is reported.
- **Reported, not scored:** uneven, obstacles 2/3 cm, per-push survival at 30,
  60 and 120 steps, episode return.

**Decision rule.**

- **Adopt v14 as the new base** if H-push holds and H-cost is not refuted.
- **H-push holds but H-general is refuted:** the policy fitted the schedule. Do
  not adopt it as a balance result. A randomised push schedule is next (own
  pre-registration).
- **H-push and H-balance both hold:** perturbation training builds the balance
  that lift needs. An obstacle curriculum on top of v14 becomes the next
  candidate (own pre-registration).
- **H-push refuted:** 5M steps of push training does not fix this embodiment.
  Record it with the Step 0 mechanism. The candidate after that is a lateral DOF
  (hip roll), an embodiment change that breaks checkpoints, not a reward tweak.

**Not controlled:**

- Evaluation episode seeds come from the transfer suite and are not checked for
  overlap with training episode seeds (as for v11).
- Push timing is fixed in training; H-general exists to detect fitting it.
- The 5M-step budget is copied from v11, not tuned.

**Out of scope:** reward changes, force ramps or curricula, randomised
schedules, sagittal pushes in training, hip roll, longer budgets. Each would
confound the single intervention.

## 2026-11-20 — Single-push screening: lateral deficit confirmed; failures lag the pulse

**Protocol:** the single-push screening pre-registration above, diagnostic
code `939486a`, unchanged during the run. Five policy seeds, 20 reference
episodes each, 48 pushed replays per reference: **4,800 push trials plus 100
unpushed reference rollouts**. All four phases were eligible in every reference.
Every replay matched the reference exactly before the push (maximum error 0),
and every push lasted 24 physics ticks. No incomplete or excluded trials.
Metadata reports an untracked v14 configuration being prepared concurrently;
the diagnostic loaded only the committed v9 config and frozen checkpoint and
normalization files, whose hashes are saved.

**Durable evidence:** `docs/experiments/push_diagnostic_2026-11-20/` contains
all 4,800 raw outcome records, sampled trajectories, eligibility and run
metadata in `seed_{21..25}.json.gz`, plus `summary.json` and schema/reproduction
instructions. Full-resolution supplementary traces remain at
`outputs/_reports/push_diagnostic/seed_S/traces.jsonl.gz`. Analysis command:
`python scripts/walker_push_summary.py`. Intervals resample 20 reference
episodes per seed, after averaging correlated phase/direction replays within
an episode. These are screening intervals, without multiplicity correction.

### Observed

**Excess falls over the matched baseline, percentage points**, averaged over
both directions in each family and all four contact phases. Each family/force
uses 160 replays per policy seed, clustered into 20 reference episodes:

| force, family | s21 | s22 | s23 | s24 | s25 |
|---|---:|---:|---:|---:|---:|
| 60 N lateral | +0.63 | −3.13 | 0 | −6.25 | 0 |
| 60 N sagittal | +1.25 | −2.50 | +2.50 | −6.25 | 0 |
| 120 N lateral | +3.75 | +1.25 | +3.13 | −3.13 | +1.25 |
| 120 N sagittal | +2.50 | −1.88 | +5.00 | −6.88 | +1.88 |
| **180 N lateral** | **+12.50** | **+17.50** | **+15.63** | **+3.75** | **+19.38** |
| **180 N sagittal** | **+6.25** | **0** | **+5.63** | **−2.50** | **+3.75** |

At 180 N, raw pushed fall rates are 12.5, 22.5, 15.6, 11.3, 19.4% lateral,
and 6.3, 5.0, 5.6, 5.0, 3.8% sagittal. Baseline fall rates over the same
phase-specific windows are 0, 5, 0, 7.5, 0%. Negative excesses at weaker forces
reflect differences on a few matched episodes, not evidence that weak pushes
improve balance.

**Primary hypothesis:** lateral minus sagittal excess falls at 180 N:

| seed | difference (points) | episode-bootstrap 95% interval |
|---|---:|---:|
| 21 | +6.25 | +1.88 to +10.63 |
| 22 | +17.50 | +10.00 to +25.00 |
| 23 | +10.00 | +3.13 to +17.50 |
| 24 | +6.25 | −0.63 to +12.50 |
| 25 | +15.63 | +8.13 to +22.50 |

**Holds by the registered point-estimate rule, exactly 3/5 seeds** (22, 23,
25 reach ≥10 points). This rule did not require the lower confidence bound
to exceed 10 points. The difference is positive in all five seeds, with
intervals excluding zero in four. The sagittal screening criterion also passes:
positive excess falls at a fixed force in 3/5 seeds (21, 23, 25 at 180 N;
their intervals also exclude zero). Within sagittal directions, **forward**
push excesses are +10, +2.5, +10, −1.25, +7.5 points; **backward** pushes
are +2.5, −2.5, +1.25, −3.75, 0. The deficit is not exclusively lateral.

**Timing:** among the 800 lateral 180 N trials there are 130 falls; the 800
sagittal trials have 41. **None of these 171 falls occurs within 0.5 s.**
Lateral per-seed median time to fall is 1.24, 0.99, 1.23, 1.28, 1.05 s;
sagittal medians are 1.13, 1.20, 0.93, 1.28, 1.13 s. These medians condition
on falling and include falls that also occurred in the reference. Only 44/130
lateral falls and 12/41 sagittal falls arrive within 1 s. This isolated-push
sample supports measuring beyond the old 30-step per-push survival window.
It does not score the separate v14 repeated-push Step 0 lag test.

**Motion/contact response (exploratory, matched at fixed time):** at the end
of a 180 N lateral pulse (0.1 s), mean absolute lateral speed is 0.210 m/s
higher and absolute roll rate 0.326 rad/s higher than the reference. At 0.5 s,
all 800 trials in each family are still observed: lateral pushes raise mean
absolute roll by 0.052 rad, absolute pitch by 0.023 rad, and the probability
of both feet being off the ground by 5.13 points. Corresponding sagittal
changes are +0.004 rad roll, +0.012 rad pitch and +2.75 points flight.
These are descriptive pooled trial averages, not independent-observation tests.
Raw records also retain full-window extrema and contact-transition counts;
those depend on survival time and should not be compared as if exposure were
constant.

**Phase:** at 180 N, double-support triggers have lateral excess falls of
17.5, 17.5, 20, 10, 27.5 points, versus flight triggers' 10, 10, 10, 0, 22.5.
Double support is at least as bad as flight in all five seeds in this sample.
There is no support here for selecting flight as the uniquely vulnerable
phase. The first-occurrence selection also changes trigger time and state;
these phase contrasts are exploratory, not causal phase effects.

### Interpretation and next decision

**Inference:** the initial lateral velocity/roll disturbance is followed by
changes to tilt and contacts before falls roughly a second later. This is
consistent with disrupted balance developing over several steps rather than
an immediate knockdown. The experiment does not distinguish controller
limitations from embodiment limits, and does not establish whether repeated
pushes accumulate damage/drift across cycles.

**Decision:** lateral recovery is a measurable target, and the forward-push
arm merits separate confirmation. Keep the independently pre-registered v14
production-schedule arm unchanged; any sagittal training is a separate
experiment. The next diagnostic is **v14 Step 0: fall timing and direction
under the repeated production push schedule, 100 episodes per seed**, as fixed
in its own entry. Its findings should distinguish acute falls from delayed or
accumulated failure before interpreting v14 training. No training was run in
this screening study.

**Limits:** only 20 independent reference episodes per policy seed, a three-
second window, cold physics worlds, world-axis directions, and raw contact
states rather than a continuous gait phase. A zero-fall 20-episode cell still
has a Wilson upper 95% bound of about 16%; an all-zero empirical bootstrap
interval does not remove this uncertainty. These numbers are not directly
comparable to the 800-step, repeated-push transfer-suite episode fall rates.

## 2026-11-27 — v14 Step 0 repeated-push telemetry

**Observed.** Ran 100 stochastic episodes per v9 checkpoint (seeds 21–25),
using the production 180 N lateral schedule and the transfer suite's
environment seed sets. The runner was committed before collecting the full
sample (`da04095`). Each checkpoint used one local evaluation worker and a
policy RNG seeded with the checkpoint seed. Stochastic actions can differ
from the historical parallel transfer run. The raw records, exact configuration,
reproduction command and pooled episode-bootstrap summary are in
[the experiment directory](experiments/v14_step0_2026-11-27/README.md).

| v9 seed | Falls / 100 | Before first push | After step 720 | Lag ≤ 60 / cycle falls | Toward last push by roll sign / post-push falls |
|---|---:|---:|---:|---:|---:|
| 21 | 54 | 0 | 5 | 20 / 49 | 10 / 54 |
| 22 | 59 | 0 | 3 | 33 / 56 | 20 / 59 |
| 23 | 71 | 2 | 9 | 31 / 60 | 11 / 69 |
| 24 | 81 | 2 | 2 | 36 / 77 | 25 / 79 |
| 25 | 70 | 0 | 0 | 20 / 70 | 28 / 70 |
| **Pooled** | **335 / 500** | **4** | **19** | **140 / 312** | **94 / 331** |

In complete push cycles, 44.9% of falls arrived within 60 steps of the last
push (95% interval 39.3–50.5%), with a median lag of 64 steps (1.07 s).
The body-roll sign agreed with the last push in 28.4% of post-push falls
(23.6–33.1%), or 27.9% when restricted to complete cycles (22.9–33.0%).

**Direction sensitivity.** The world-y component of the torso's up vector at
termination agreed with the last push in 291/331 post-push falls, 87.9%
(84.3–91.3%). This supplementary measure differs from the registered roll
score in 241 episodes. The median absolute wrapped yaw change from reset was
72°, and 120/331 changed by at least 90°. Body roll and world lateral tilt
measure different quantities when the robot turns. Tilt direction at
termination describes orientation and does not measure the direction of COM
travel or establish which push caused a given fall.

**Registered verdict: delayed/cumulative.** The timing interval does not lie
entirely above 50%, so it fails the acute criterion regardless of direction
measure. The experiment distinguishes timing relative to the last push. It
cannot distinguish the delayed effect of a single push from accumulation over
multiple cycles. The world-axis result indicates that a late fall can still
be aligned with the last push. The separately registered v14 training and
evaluation criteria remain applicable. This run completed telemetry only.

## 2026-11-27 — v14 Push-Recovery Continuation: Result (adopt; H-balance refuted)

**Run.** Training followed the 2026-11-20 pre-registration unchanged (provenance
in [`training_launch.txt`](experiments/v14_push_2026-11-27/training_launch.txt)):
5M steps from each v9 `final_model.zip`, seeds 21–25, 24 envs, sequential.
Evaluation used `scripts/walker_v14_evaluation.py` (`8f38285`, committed before
the full run). The scorer `scripts/walker_v14_score.py` (`dcf4691`) was committed
before any result existed. It reads "flat falls within 10 points of v9"
one-sided: v14 may fall less, but no more than 10 points more. 100 stochastic
episodes per policy, seed and condition, v9 and v14 on the same episode seeds.
Raw episode records and per-seed scores are in
[the experiment directory](experiments/v14_push_2026-11-27/README.md).
"Improves" means v14's Wilson 95% fall interval lies entirely below v9's (\*).

| Seed | Push 180 N | P-strong 240 N | P-timing 90-step | Flat | Flat displacement (m) | Forced lift 0.4 |
|---|---:|---:|---:|---:|---:|---:|
| 21 | 57 → 26\* | 89 → 59\* | 69 → 36\* | 4 → 12 | 13.62 → 12.58 | 28 → 17 |
| 22 | 67 → 27\* | 97 → 67\* | 70 → 35\* | 5 → 5 | 13.51 → 13.22 | 25 → 15 |
| 23 | 61 → 21\* | 97 → 68\* | 83 → 26\* | 6 → 6 | 12.97 → 12.64 | 29 → 22 |
| 24 | 73 → 29\* | 96 → 64\* | 90 → 41\* | 10 → 8 | 12.98 → 12.33 | 48 → 41 |
| 25 | 78 → 28\* | 96 → 67\* | 83 → 36\* | 6 → 3 | 13.02 → 13.62 | 25 → **44** |
| **Pooled** | **336 → 131** | **475 → 325** | **395 → 174** | **31 → 34** | | **155 → 139** |

**Registered verdicts.**

- **H-push holds, 5/5.** 180 N push falls drop by 31–50 points in every seed.
- **H-general holds, 5/5 on both held-out conditions.** 240 N falls drop 29–32
  points and the 90-step schedule 33–57 points. The policy did not just learn
  the trained schedule; it tolerates a stronger push and a different timing it
  never trained on.
- **H-cost holds.** Flat falls are within 10 points in 5/5 seeds (the largest
  rise, seed 21's 4 → 12, has overlapping intervals). Flat displacement is
  within 10% in 5/5 (−7.6% to +4.6%).
- **H-balance refuted, 0/5.** Forced-lift falls at dose 0.4 do not improve
  under the registered test in any seed. Four seeds fall numerically less
  (7–11 points) with overlapping intervals. Seed 25 is significantly **worse**
  (25 → 44; intervals 17.5–34.3% vs 34.7–53.8%). Push training did not buy
  tolerance of a swing-leg perturbation.

**Decision (registered rule): adopt v14 as the new base.** H-push holds and
H-cost is not refuted. H-general holds, so the schedule-fitting branch (a
randomised schedule next) is not triggered. H-balance is refuted, so the
"obstacle curriculum on v14" branch, which required H-push and H-balance, is
not triggered either. The pre-registration names no follow-up for this
outcome; the next target is open.

**Reported, not scored.**

- **Flat return fell in 5/5 seeds:** 1356 → 1166, 1383 → 1309, 1360 → 1213,
  1303 → 1145, 1348 → 1306 (−3% to −14%). Displacement and falls held, so the
  loss is in other reward terms; which ones was not measured. This is the cost
  H-cost was not designed to see.
- **Uneven (2.5 cm):** 301 → 226 pooled; improves in 2/5 (seeds 22, 23: 52 → 22,
  73 → 26), not in the others (seed 21 68 vs 61).
- **Obstacles:** 2 cm improves in 2/5 (22: 98 → 73, 23: 98 → 80); 3 cm and
  10 cm stay at 98–100% for both policies.
- **Per-push survival at 180 N, pooled:** 30 steps 1936/1957 (v9) vs 2610/2618
  (v14); 120 steps 1464/1957 (74.8%) vs 2125/2618 (81.2%). v14 survives longer
  and so receives more pushes; these rates are conditioned on reaching the
  push and are not a paired comparison.
- **Push-episode return and distance:** return up in 5/5 (pooled mean 857 →
  1069), displacement 9.0 → 11.7 m, because episodes last longer.
- **Forced-lift clearance at dose 0:** within −4.5 to +1.1 mm of v9; push training
  does not change natural swing height.

**What this does and does not show.** Training on the perturbation fixed it
again, as uneven training fixed uneven terrain in v11, and here it also
generalised to held-out push strength and timing. This was an embodiment
without hip or ankle roll, so lateral recovery is achievable through stepping
and yaw. It does not show general balance: the swing-leg perturbation that
capped clearance on 2026-11-18 is not tolerated better, and one seed is worse.
Step 0 called the v9 failure delayed/cumulative; v14 was not re-run through
Step 0, so whether it fixes the delayed or the cumulative part is not known.
Not controlled: episode-seed overlap with training; the copied 5M budget;
stochastic actions on a single worker, not the historical parallel transfer
run, so v9 numbers here differ slightly from the 2026-11-18 report (push
57–78% here vs 49–75% there).

## 2026-11-27 — Where v14's Flat Return Went (per-component telemetry)

**Question.** v14 is adopted, but its flat return is 3–14% below v9 in 5/5
seeds while flat falls and displacement held. Which reward terms carry the
drop? Telemetry only; no hypothesis was registered, but the reading rule was
fixed in the script before the full run (`afc615e`): a term is a **consistent
contributor** if its v14 − v9 episode-total interval (95% bootstrap, episodes
resampled independently per policy) lies entirely below 0 in ≥4/5 seeds.

**Method.** `scripts/walker_flat_reward_decomposition.py` replays the
registered evaluation's flat condition (100 stochastic episodes, same episode
seeds and action-RNG seeding). The reward is an exact sum of named terms, and
every step's term sum matched its reward to float32 precision. All ten
policy-seed mean returns reproduce the registered evaluation exactly. Raw
records are in [the experiment directory](experiments/v14_flat_reward_2026-11-27/README.md).

**Per seed, v14 − v9 mean episode total** (\* = interval entirely below 0):

| Seed | Return | Velocity | Phase contact | Flight | Bilateral clearance | Orientation | Action rate | Gait symmetry | Action | Touchdown rate |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 21 | −189 | −80.1\* | −64.4\* | −16.5\* | +1.0 | −12.6\* | −1.9\* | −0.5 | −1.5\* | −1.3\* |
| 22 | −75 | −44.0\* | −12.1 | −5.8 | −4.1 | +0.9 | −2.0\* | −2.4\* | −2.9\* | −1.4\* |
| 23 | −146 | −59.9\* | −21.0 | −21.5\* | −13.8\* | −3.3\* | −7.1\* | −15.9\* | −1.4\* | −1.6\* |
| 24 | −157 | −60.8\* | −26.3 | −25.0\* | −30.8\* | −1.5\* | −10.3\* | +0.2 | −1.1\* | −2.1\* |
| 25 | −42 | −5.8 | +14.4 | −20.6\* | −1.5 | −14.3\* | −4.3\* | −3.0\* | −2.6\* | −0.6\* |
| **Share of pooled drop (−609)** | | **41%** | 18% | **15%** | 8% | **5%** | **4%** | 4% | **2%** | **1%** |

Consistent contributors (bold share): velocity 4/5, flight 4/5, orientation
4/5, action rate 5/5, action 5/5, touchdown rate 5/5 — together 68% of the
pooled drop. Not consistent: phase contact (18%, but 1/5; seed 21 alone gives
−64), bilateral clearance (8%, 2/5), gait symmetry (4%, 3/5), phase double
support (2%, 2/5). Alive, fall and stance slip are below 0.5% each. No term
offsets the drop.

**Velocity, split.** The term pays `clip(v_x, 0, 1 m/s)` per step, so an
episode's velocity total cannot exceed about 60 × forward displacement; speed
above 1 m/s or below 0 is unpaid. The ratio of velocity total to that bound
fell in 5/5 seeds (v9 0.957–0.998, v14 0.922–0.947). Splitting the −251
pooled velocity loss:

- **−149 from more clipping** (negative in 5/5 seeds, −17 to −42): v14's forward
  speed varies more, so more of it falls outside [0, 1] m/s. Which side was
  not recorded.
- **−102 from less displacement** (4/5 seeds; seed 25 walks 0.6 m further).
  Seed 21's −63 is largely its extra falls (episodes 788 → 742 steps).

**Gait, from the env's episode summary** (+/\* = interval above/below 0):

- Flight fraction up in 5/5 seeds (0.17–0.20 → 0.19–0.24).
- Squared action norm per step up in 5/5, by 10–23% (0.73–0.84 → 0.81–1.03).
- Progress per alternating touchdown down in 4/5 (0.26–0.28 → 0.24–0.28 m),
  while the alternating-touchdown rate is unchanged except in seed 24 (−2%).
- Mean absolute tilt up in seed 21 only.

**Reading.** v14's flat gait is more vigorous and less even: larger actions,
more flight, shorter progress per step, and a forward speed that swings
further from the 1 m/s cap. Two thirds of the lost return comes from small,
consistent charges for exactly that: wasted speed, flight, action size and
action rate, orientation, touchdown rate. The rest is seed-specific (seed 21's
phase-contact loss and falls; seeds 23–24's clearance). That a push-trained
policy keeps a more energetic gait on flat fits a robustness-for-economy
trade, but this telemetry is observational: it shows where the reward went,
not that push training caused that gait for that reason. Not measured: per-step
velocity (which side of the clip), and whether the cost shrinks with further
flat training.

## 2026-11-27 — v14's Flat Velocity Loss Split: Overspeed vs Backward (and a v9 scoring artefact)

**Question.** The previous entry attributed −149 of v14's −251 flat velocity
loss to "more clipping" outside [0, 1] m/s without knowing which side. How much
is overspeed (> 1 m/s) and how much is backward motion? Telemetry only. The
reading rule was committed with the script before the full run (`ca90453`):
**overspeed-driven** if the v14 − v9 overspeed interval lies above 0 in ≥4/5
seeds and the pooled overspeed delta is ≥0.8 × the pooled clip-loss delta; **no
extra clip loss at 1 m/s** if the pooled clip-loss delta is ≤0.

**Measurement defect found first.** The evaluation env (`walker_diagnostics._evaluation_env`)
builds the reward from the YAML, so v9 is scored at its *initial* ramp target
of 0.15 m/s, not the 1.0 m/s its `velocity_target_ramp` ended training at. v14
pins 1.0. Below 1 m/s, v9 is therefore paid a full 1.0 per step for any speed
≥ 0.15 m/s. The target enters only `info` and the velocity term, never the
observation, so the rollouts are identical either way. Falls, displacement and
gait metrics, and therefore the H-cost verdict and v14's adoption, are
unaffected. Every *return* comparison against v9 made through this tooling is
not like-for-like: the registered v14 flat returns, and the velocity share in
the previous entry. The same applies to any config whose ramp start differs
from its end (v2–v10 family, `walker_low_velocity_candidate`). This entry
rescores both policies exactly at the common 1 m/s target from logged speeds.

**Method.** `scripts/walker_flat_reward_decomposition.py` replays the registered
flat condition and logs each step's `lin_vel_x` (100 stochastic episodes per
policy and seed). At every step it checks that the velocity term equals
clip(v, 0, t) / t at the configured t; that held to 1e-9. All ten mean returns
reproduce the registered evaluation exactly. At t = 1 m/s, per episode,
Σclip(v) = Σv − O + B, with O = Σmax(v − 1, 0) and B = Σmax(−v, 0).
Overspeed lowers the paid total. Backward motion *raises* it relative to Σv:
negative speed is paid 0, not charged. Raw records and per-step speeds are in
[the experiment directory](experiments/v14_flat_velocity_2026-11-27/README.md).

**Per seed, v14 − v9 mean per episode** (speeds in m/s × steps; \* = interval
below 0, + = above 0). "v9 artefact" is v9's velocity term at 0.15 minus at 1.0:

| Seed | Return as evaluated | Return at 1 m/s | Velocity term at 1 m/s | Σv | Overspeed O | Backward B | Clip loss O − B | v9 artefact |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 21 | −189\* | −159\* | −49.8\* | −63.0\* | −13.1\* | +0.11+ | −13.2\* | 30.3 |
| 22 | −75\* | −43 | −12.2 | −17.0 | −4.6\* | +0.15+ | −4.8\* | 31.8 |
| 23 | −146\* | −97\* | −10.1 | −19.1 | −9.6\* | −0.63\* | −9.0\* | 49.9 |
| 24 | −157\* | −117\* | −20.7 | −39.0 | −18.3\* | +0.02+ | −18.3\* | 40.0 |
| 25 | −42 | −8 | +27.8+ | +35.9+ | +8.1+ | −0.06\* | +8.2+ | 33.6 |
| **Pooled** | **−610** | **−424** | **−65** | **−102** | **−37.5** | **−0.4** | **−37.1** | **186** |

**Result: no extra clip loss at 1 m/s** (pooled clip-loss delta −37). The
overspeed interval lies above 0 in 1/5 seeds (25).

- **Backward motion is negligible for both policies:** at most 0.8 speed-steps
  per episode, which is at most 0.014 m of lost displacement. Its deltas
  exclude 0 but are under 1 unit in every seed.
- **Overspeed is large but v14 has less of it.** Both policies spend about half
  to two thirds of steps above 1 m/s: v9 53–69%, v14 47–67%. The excess
  averages 0.069–0.089 m/s per step for v9 and 0.055–0.084 for v14. v14's
  overspeed is lower in 4/5 seeds (−4.6 to −18.3); only seed 25, which also
  walks further, overspeeds more. Mean speed is v9 0.99–1.04 and v14
  0.97–1.03 m/s.
- **Speed variability is unchanged.** The per-episode speed std is 0.17–0.20
  m/s, and no seed's v14 − v9 interval excludes 0. The previous entry's
  reading that "v14's forward speed varies more" and "swings further from the
  1 m/s cap" is **refuted**.
- **The −149 "more clipping" was the v9 scoring artefact**, with a little
  more. It reconciles exactly: −149 = −186 (artefact) + 37 (v14's lower clip
  loss) − 0.4 (sampling residual). The −102 displacement part stands (it is
  −102 in Σv).

**Corrected flat return gap (common 1 m/s target).** v14 − v9 is −8 to −159
per episode: 0.6–12.0% of v9's return, not 3–14%. It is significant in 3/5
seeds (21, 23, 24), not 5/5. Shares of the pooled −424, with the number of
seeds whose interval lies below 0:

| Term | Share | Seeds below 0 |
|---|---:|---:|
| Phase contact | 26% | 1/5 |
| Flight | 21% | 4/5 |
| Velocity (at 1 m/s) | 15% | 1/5 |
| Bilateral clearance | 12% | 2/5 |
| Orientation | 7% | 4/5 |
| Action rate | 6% | 5/5 |
| Gait symmetry | 5% | 3/5 |
| Phase double support | 3% | 2/5 |
| Action | 2% | 5/5 |
| Touchdown rate | 2% | 5/5 |

Consistent contributors (≥4/5) are flight, orientation, action rate, action and
touchdown rate: **38%** of the corrected gap, not 68%. Velocity drops out as a
consistent contributor. Its remaining loss is lower distance, concentrated in
seed 21's extra falls (788 → 742 steps).

**Reading.** v14's flat cost is smaller than reported. What survives is
seed-specific (seed 21's phase contact and falls, seeds 23–24's clearance)
plus small consistent charges for flight, orientation and action effort. The
gait-summary findings (more flight, 10–23% larger actions, shorter progress
per touchdown) are unaffected. The "wasted speed" story is not supported: v14
runs, if anything, closer to the 1 m/s cap. Observational, as before. Not
done: the evaluation tooling still scores ramped configs at the ramp start.

## 2026-11-27 — Fix: evaluation scores ramped configs at the ramp's end target

The scoring artefact in the previous entry is fixed. A new task hook,
`TaskSpec.evaluation_env_config(env_cfg, training_cfg)`, maps a config to the
env its trained policy is scored under. The walker implements it as
`ramp_end_env_config`: with `training.velocity_target_ramp` set, the reward's
`target_velocity` is the ramp's `end`, and `velocity_sigma = sigma_fraction ×
end` when `sigma_fraction` is set. Every walker evaluation path goes through
it: CLI `eval` (and `multi-seed`), the best-model eval env during training,
`walker_diagnostics._evaluation_env` (all analysis scripts), fall-telemetry
rendering and `render-replay`. Training envs are untouched, since the ramp
callback still drives them.

**Consequences.**
- Rollouts are unchanged, because the target is not in the observation. Falls,
  displacement and gait metrics from earlier runs stay valid.
- **Returns change** for ramped configs (v2–v10 family,
  `walker_low_velocity_candidate`). Earlier recorded returns for them were
  scored at the ramp start and are not comparable with returns produced from
  now on.
- Re-running the registered v14 evaluation reproduces its v14 numbers and its
  falls, but not its v9 returns.
- Best-model selection for future ramped runs now compares every evaluation at
  the final target. Before, it compared them at the start target while the
  training target moved.
- The fix assumes the run finished the ramp. A checkpoint taken mid-ramp is
  scored at the end target, not the one it was trained at.

**Check.** Replaying v9 and v14 seed 21 on flat through the fixed env
reproduces the previous entry's `return_at_ref` for all ten episodes to 1e-6,
with v9 now at target 1.0. A regression test builds the v9 evaluation env and
asserts it reports `target_velocity == 1.0` while the config still holds 0.15.

## 2026-11-27 — v14 paired first-obstacle diagnostic

### Observed

Five v14 final checkpoints, seeds 21–25, each ran 100 stochastic triplets
with flat, one 2 cm box, and one 3 cm box at the same first-obstacle location.
All 1,000 obstacle replays matched the flat action, observation, and sampled
torso state up to the first contact manifold. Replays without a manifold
matched for the full episode. The protocol was committed as `893a6ac`
before the full run. Raw traces, per-seed counts, and run provenance are
retained in [the experiment directory](experiments/v14_first_obstacle_2026-11-27/README.md).

| Condition | Right foot passed | Left foot passed | Both feet and torso crossed | Crossed and survived 60 steps | Full episode falls |
|---|---:|---:|---:|---:|---:|
| Flat reference | 492/500 | 492/500 | 492/500 | 491/500 | 38/500 |
| 2 cm | 420/500 | 418/500 | 413/500 | 343/500 | 185/500 |
| 3 cm | 284/500 | 288/500 | 273/500 | 194/500 | 318/500 |

Every obstacle crossing involved loaded foot contact by the crossing step.
Foot passage measures whether the whole foot box got beyond the obstacle.
The v14 physics has shin colliders disabled, so these trials cannot measure
shin-strike risk. The transfer suite's 98–100% falls at 3 cm were on a course
with repeated boxes. The single-box fall rate was 63.6%.

Among pairs where flat crossed and survived 60 steps and the obstacle arm failed
that criterion, the failure modes were:

| Height | Adverse pairs | Fell before crossing with front-face foot contact | Fell before crossing with other loaded contact | Fell within 60 steps after crossing | Front-face share (95% interval) |
|---|---:|---:|---:|---:|---:|
| 2 cm | 148 | 66 | 12 | 70 | 44.6% (36.8–52.6%) |
| 3 cm | 297 | 201 | 17 | 79 | 67.7% (62.9–72.5%) |

The registered 3 cm hypothesis holds pooled across checkpoints. Its
front-face share by seed was 25/59, 6/35, 25/45, 66/74, and 79/84. The 2 cm
contrast is inconclusive. At 3 cm, the median delay from first loaded contact
to fall in the front-face pre-crossing group was 35 steps (0.58 s). The
post-crossing group fell a median 27 steps after crossing. Loaded front-face
contact also occurred in 44 of the 194 successful 3 cm trials.

### Interpretation

The matched trials implicate the obstacle in the fall excess. The contact
and timing data point to entry and foot placement as the first target at
3 cm, with the strongest entry failures in seeds 24–25. An entry contact
can also be survived, and post-crossing loss accounts for 79/297 adverse
trials. An intervention should therefore be scored on successful passage
with recovery. The data do not isolate the effect of a front-face strike
from gait state at the time of contact.

## 2026-11-27 — v15 fixed-height obstacle continuation (pre-registration)

**Hypothesis.** Training on 2.5 cm obstacles improves 3 cm passage with
recovery on at least four of the five v14 seeds. The 2.5 cm height sits
between the measured 2 and 3 cm conditions, which yielded 69% and 39%
single-box passage with 60-step survival.

**Intervention.** Continue each v14 `final_model.zip` for 5M PPO steps
(seeds 21–25, 24 CPU environments per seed, sequential seed runs,
`OMP_NUM_THREADS=1 MKL_NUM_THREADS=1`). Copy the v14 config, replacing the
terrain with the production `obstacles` preset at fixed
`obstacle_height: 0.025` and changing the experiment name. Use the
production randomized spacing and fixed box height. Keep the checkpoint's
normalizer and v14 physics, observations, rewards, and termination.
Frozen v14 is the practical deployment control. This design measures the
effect of the continuation as a package.

**Evaluation.** Freeze the evaluator settings before collecting results.
Evaluate both policies on the same 100 stochastic episode seeds per
checkpoint and condition. For the primary test, use the single-box 3 cm
protocol above with fresh paired episode seeds
`150000 + 1000 * seed + index`. Count crossing followed by 60 steps without
a fall as success. Report pre-crossing front-face contact failures and
post-crossing falls using the same definitions. Evaluate repeated 3 cm
boxes with the production transfer suite as the course-level check. Use
flat, 180 N training-schedule pushes, and both v14 held-out push conditions
for retention.

**Decision.** Count a primary win when v15's 95% Wilson success interval
lies entirely above v14's. The hypothesis holds at 4–5 wins, is refuted at
0–1, and is otherwise inconclusive. Adopt only if the primary holds, the
repeated 3 cm fall interval lies entirely below v14's in at least 3/5 seeds,
and each retention condition passes in at least 4/5 seeds. Retention means
no more than 10 percentage points of extra falls in each condition and
flat displacement at least 90% of v14's. If the primary holds and the
course check fails, use course telemetry to examine repeat exposures before
adoption. If the primary fails, retain v14. Training has not started.

## 2026-11-27 — Ramp-End Rescore: v9's Stored Returns At 1 m/s

**Question.** With the evaluation env fixed, what do the stored comparisons
against ramped configs read when every return is scored at 1 m/s?

**What can be re-scored.** Only v9 among the ramped configs still has
checkpoints. v2–v8, the v7 corrected rerun and v8 survive only as ledger text.
Their recorded verdicts were gait-gate, fall and displacement verdicts, which
the target never affected. v10 and `walker_low_velocity_candidate` are being
retrained from scratch (seeds 21–25) to be scored at 1 m/s; those are new
policies and get their own entry.

**Method.** Re-ran, through the fixed path, the registered v14 evaluation's v9
arm (8 conditions + forced lift, 100 stochastic episodes per cell, the same
episode seeds) and the 2026-11-18 forced-lift study (40 paired episodes per
dose). Raw records:
[`experiments/ramp_end_rescore_2026-11-27/`](experiments/ramp_end_rescore_2026-11-27/README.md).
**Check:** every episode's length, fall flag, displacement and push schedule
reproduces exactly (0 mismatches over 4,000 transfer episodes checked row by
row, the five dose-0.4 summaries and the 35 forced-lift cells),
so only returns moved, as expected.

**Corrected v14 − v9 table** (pooled means over seeds 21–25; v14's returns are
unchanged because it was never ramped; intervals are paired 95% bootstraps over
episode seeds):

| Condition | v9 @ 0.15 (registered) | v9 @ 1.0 | v14 | v14 − v9 registered | v14 − v9 corrected | Seeds sig. up / down |
|---|---:|---:|---:|---:|---:|---:|
| flat | 1350 | 1313 | 1228 | −122 | −85 | 0 / 3 |
| uneven 2.5 cm | 941 | 857 | 961 | +20 | +104 | 2 / 1 |
| obstacles 2 cm | 298 | 261 | 427 | +129 | +166 | 4 / 0 |
| obstacles 3 cm | 189 | 158 | 195 | +6 | +37 | 4 / 1 |
| obstacles 10 cm | 140 | 117 | 109 | −31 | −8 | 0 / 5 |
| push 180 N | 858 | 822 | 1069 | +211 | +247 | 5 / 0 |
| push 240 N | 493 | 462 | 765 | +272 | +302 | 5 / 0 |
| push 90-step | 721 | 686 | 997 | +277 | +311 | 5 / 0 |

**Reading.**
- v9's returns *fall* at the correct target, by 23–84 per episode. At 0.15 m/s,
  a ~0.85 m/s gait saturated the velocity term on almost every step, so the
  registered table overpaid v9. Every v14 − v9 delta moves in v14's favour by
  about 30–85.
- Flat: the gap shrinks from −122 to −85 and is significant in 3/5 seeds
  (21, 23, 24). This matches the flat decomposition entry's corrected 0.6–12%.
- Uneven: from roughly even (+20) to +104 for v14. Seeds 22 and 23 gain,
  seed 21 still loses.
- 3 cm obstacles: from +6 to +37, now significantly higher in 4/5 seeds. Falls
  stay at 98–100% for both policies, so this is v14 surviving slightly longer
  before the same fall, not crossing more.
- 10 cm: v14 is still lower in 5/5, but by 5–11, not ~31.
- **No registered verdict changes.** H-push, H-general, H-cost and H-balance
  were scored on falls and displacement, which reproduce exactly.

**Forced lift (2026-11-18), rescored.** Test doses are unchanged (clearance is
unaffected). Paired return differences at the test dose: s21 −371 → −377,
s24 −1149 → −1144, s25 −285 → −302, all intervals still entirely below 0.
Verdict unchanged: (a) holds 3/5, (c) not met (s22/s23 never reach +3 mm),
(b) 0/5. Return differences were dominated by falls, which the target does
not touch. The v14 evaluation's dose-0.4 cells shift by at most 18.

**Not re-scored, and why.** The v9 transfer reports of 2026-11-16 (in
`outputs/_reports/`) were cited only for fall rates. The 2026-11-18 lift-cost
regression, the push diagnostic and Step 0 used rewards only as telemetry, and
no verdict rests on them. Their velocity-term values remain 0.15-scored.

## 2026-11-28 — Ramp-End Rescore: v10 And Low-Velocity Retrained, Scored At 1 m/s

**Question.** v10 and `walker_low_velocity_candidate` had no surviving
checkpoints to re-score. Retrained from scratch on seeds 21–25, where do they
sit in the corrected 1 m/s comparison?

**What these runs are.** Each config is the current YAML, trained from
scratch: 10M steps, 24 envs, 0.15 → 1.0 m/s ramp over 3M steps, commit 8a14d82.
Both are new policies, not re-scores of the originals:
- v10 was a single seed (21) on 2026-08-02; it is now five.
- Low-velocity's 2026-07-27 policies resumed a chain of earlier checkpoints
  (stochastic balance → low velocity → `velocity_sigma_010`) that cannot be
  rebuilt. These runs are a new from-scratch baseline. Its YAML header still
  says "resume from the stochastic-balance checkpoint", but the config sets no
  resume path.

v9's checkpoints date from 2026-11-16. The env refactors since (module split,
config validation) were meant to preserve behaviour. Even so, a v10 − v9
difference also includes any drift since then, not only `stance_duty`
0.6 → 0.65, which is the only config difference.

**Method.** The same eight conditions and forced-lift doses as the registered
v14 evaluation, 100 stochastic episodes per cell, the same episode seeds. All
four policies are paired per seed. Raw records and the reproduce command:
[`experiments/ramp_end_rescore_2026-11-27/`](experiments/ramp_end_rescore_2026-11-27/README.md)
(`retrain_summary.json`).

**Returns are each config's own reward**, so they compare like-for-like only
within a reward family. v9, v10 and v14 share the clipped-linear velocity
term; v14 adds push-continuation terms. Low-velocity uses a Gaussian velocity
term (σ 0.25) with different alive and penalty weights, so its returns are on
another scale. **Falls and displacement are reward-free** and compare across
all four.

**Corrected comparison at 1 m/s** (pooled over seeds 21–25; R = mean return,
F = fall rate, D = mean forward displacement in m):

| Condition | v9 R / F / D | v14 R / F / D | v10 R / F / D | low-vel R / F / D |
|---|---|---|---|---|
| flat | 1313 / 6% / 13.2 | 1228 / 7% / 12.9 | 1279 / 7% / 13.1 | 564 / 35% / 9.7 |
| uneven 2.5 cm | 857 / 60% / 8.0 | 961 / 45% / 9.2 | 687 / 77% / 6.6 | 393 / 69% / 7.2 |
| obstacles 2 cm | 261 / 99% / 3.2 | 427 / 90% / 5.0 | 297 / 99% / 3.5 | 92 / 99% / 2.3 |
| obstacles 3 cm | 158 / 100% / 2.1 | 195 / 99% / 2.6 | 173 / 100% / 2.3 | 56 / 100% / 1.6 |
| obstacles 10 cm | 117 / 100% / 1.6 | 109 / 100% / 1.6 | 113 / 100% / 1.6 | 55 / 100% / 1.5 |
| push 180 N | 822 / 67% / 9.0 | 1069 / 26% / 11.7 | 844 / 60% / 9.5 | 518 / 45% / 9.1 |
| push 240 N | 462 / 95% / 5.4 | 765 / 65% / 8.8 | 471 / 92% / 5.8 | 407 / 69% / 7.5 |
| push 90-step | 686 / 79% / 7.7 | 997 / 35% / 11.1 | 720 / 72% / 8.3 | 467 / 57% / 8.4 |

Seeds with a significant paired difference (95% bootstrap over episode seeds),
shown as up / down:

| Condition | v10 − v9 return | v10 − v9 disp. | v10 − v14 return | v10 − v14 disp. | low-vel − v14 disp. |
|---|---:|---:|---:|---:|---:|
| flat | 2 / 2 | 1 / 2 | 3 / 2 | 3 / 0 | 0 / 5 |
| uneven | 1 / 2 | 1 / 3 | 0 / 3 | 0 / 5 | 0 / 3 |
| obstacles 2 cm | 3 / 2 | 3 / 2 | 2 / 3 | 1 / 3 | 0 / 4 |
| obstacles 3 cm | 3 / 2 | 3 / 2 | 2 / 2 | 2 / 2 | 0 / 5 |
| obstacles 10 cm | 1 / 3 | 1 / 1 | 2 / 1 | 3 / 1 | 1 / 2 |
| push 180 N | 1 / 0 | 1 / 0 | 0 / 5 | 0 / 5 | 0 / 4 |
| push 240 N | 1 / 0 | 0 / 1 | 0 / 5 | 0 / 5 | 0 / 3 |
| push 90-step | 1 / 0 | 1 / 0 | 0 / 5 | 0 / 5 | 0 / 5 |

**Reading.**
- **v10 is indistinguishable from v9, not better.** Flat return and
  displacement split 2/2 and 1/2 across seeds; most conditions split the same
  way. Two conditions stand out:
  - On uneven ground v10 falls more (77% vs 60%; displacement lower in 3/5).
  - Under pushes it falls slightly less (60% vs 67% at 180 N), but only one
    seed is significant.

  This agrees with the 2026-08-02 rejection, which rested on gait-gate metrics
  that returns never touched.
- **v10 is bimodal across seeds.** On flat ground, seeds 21 and 22 fall in
  16% and 11% of episodes (returns 976 and 1120). Seeds 23–25 fall in 2% each
  (1339–1528). The original single-seed v10 (seed 21, 20% falls over 20
  episodes) sat in the weaker mode. A single seed would not have shown that.
- **v14 beats v10 under every push condition in 5/5 seeds**, on return and
  displacement, and on uneven displacement in 5/5. On flat ground v10 walks
  slightly further (displacement up in 3/5 seeds, down in 0). That is the
  same flat cost v14 pays against v9.
- **The from-scratch low-velocity baseline is the weakest walker on flat
  ground.** It falls in 35% of episodes (22–43% by seed) and covers 9.7 m
  against 12.9–13.2 m for the others, with displacement lower than v14 in 5/5
  seeds. That is close to the 2026-07-27 resumed lineage (stochastic falls
  25–60%, 5.7–10.4 m), so retraining from scratch did not change the picture.
- **Low-velocity survives pushes better than v9 and v10, but not v14.** Its
  fall rates are 45% / 69% / 57% at 180 N / 240 N / 90-step, against 60–95%
  for v9 and v10 and 26–65% for v14. Its push displacement beats v9's in 4/5
  seeds at 240 N. It falls more on flat ground yet less when pushed, which
  fits a slower, lower-energy gait, not better balance. This is an
  observation, not a tested mechanism.
- **Forced lift at dose 0.4 does not transfer to low-velocity.** Its swing
  clearance at that dose is 6–14 mm, against 18–35 mm for the clipped-linear
  family, and the return change is indistinguishable from 0 in 5/5 seeds. The
  dose scale assumes the clipped-linear gait, so low-velocity's forced-lift
  row is not comparable.

**Decision.** No standing changes. v14 remains the adopted policy. v10 stays
rejected, now on five seeds. The low-velocity config is not a candidate. Its
only edge is push survival over v9 and v10, which v14 already exceeds on
every push condition.

## 2026-11-28 — Does A Slower Gait Explain Low-Velocity's Push Survival? (pre-registration)

**Hypothesis (H-slow).** The from-scratch low-velocity baseline survives
180 N pushes better than v9 and v10 (45% falls against 67% and 60%)
because it walks more slowly, not because it balances better. The entry
above recorded this as an untested observation.

**Measurement.** Use the four seed 21–25 `final_model.zip` checkpoints
(low-vel, v9, v10, v14) on `flat` and `push_180` (180 N lateral push at the
torso COM for 0.1 s every 120 steps). Run 100 stochastic episodes per
policy, seed and condition through the evaluation env (1 m/s scoring). Use
episode seeds `seed..seed+99`, the same seeds as the registered v14
evaluation, so episodes are paired across policies. Record per step:
`lin_vel_x`, the debounced foot touchdown flags and push events. Control
runs at 60 Hz.

- **Steady forward velocity:** mean `lin_vel_x` from step 120 on, dropping
  the 30 steps before a fall.
- **Cadence:** touchdowns of either foot per second over the same window.
- **Step length:** steady velocity divided by cadence.
- **Pre-push velocity:** mean `lin_vel_x` over the 30 steps before each
  push.
- **Push survived:** no fall within 60 steps of the push. Every push is
  followed by at least 79 observable steps before the 800-step limit.

**Predictions and decision rules.**
1. **P1, slower.** Low-vel's per-seed steady flat velocity is below each
   of v9, v10 and v14 in at least 4/5 seeds. The same holds for its mean
   pre-push velocity on `push_180`. Cadence and step length are reported
   to show how it is slower; they are not part of the decision.
2. **P2, speed predicts survival within a policy.** Pushes taken at lower
   pre-push velocity survive more often within each of v9 and v10.
   Measure this as a negative point-biserial correlation between
   pre-push velocity and survival in at least 4/5 seeds per policy.
3. **P3, matched comparison.** Bin the pooled pre-push velocities of each
   pair (low-vel with v9, low-vel with v10) into quintiles. Compare
   survival within bins and take the bin-weighted mean difference
   (weight = smaller of the two counts). Pool over seeds and get a 95%
   cluster bootstrap over episodes. Compare it with the raw survival
   difference over the same pushes.

**H-slow holds** if P1 holds and, for both v9 and v10:
- P2 holds, and
- the matched advantage is under half the raw advantage, with an interval
  that includes 0.

**H-slow is refuted** if P1 fails, or if for either reference the matched
advantage keeps at least half the raw advantage with an interval above 0.
Anything else is **inconclusive**.

If fewer than 20% of the pair's pushes fall in bins that both policies
populate (at least 10 pushes each), matching is **untestable** for that
pair and is reported as such.

v14 is a counter-check, not a test: it is fast and survives pushes best.
Push survival is conditional on reaching the push, and low-vel falls more
on flat ground, so its pushed episodes are a survivor subset. This is
stated as a limitation, not corrected for. No measurements have been
taken.

## 2026-11-28 — Slower-Gait Test Of Low-Velocity's Push Survival: Result (H-slow refuted)

Scores the pre-registration above. Data, script and run record are in
`docs/experiments/gait_speed_2026-11-28/` (`scripts/walker_gait_speed.py`,
commit 4834a0d). There were 100 stochastic episodes per policy, seed and
condition on the registered episode seeds. Every per-seed fall count
reproduces the registered and retrain evaluations exactly (for example,
low-vel flat [41, 39, 22, 29, 43] and push_180 [62, 50, 26, 36, 53]), so the
episodes are the same ones.

Per-seed ranges over seeds 21–25 (flat; push_180 is within 0.03 m/s and
0.5 Hz of flat for every policy):

| Policy | Steady velocity (m/s) | Pre-push velocity (m/s) | Cadence (Hz) | Step length (m) | Per-push survival (60 steps) |
|---|---|---|---|---|---|
| low-vel | 0.94–1.01 | 0.96–1.01 | 6.2–6.9 | 0.14–0.16 | 91.8–97.8% |
| v9 | 1.04–1.08 | 1.03–1.08 | 3.8–4.0 | 0.27–0.28 | 89.5–96.7% |
| v10 | 1.04–1.12 | 1.01–1.10 | 3.7–4.5 | 0.23–0.30 | 88.4–97.3% |
| v14 | 1.01–1.07 | 1.01–1.06 | 3.9–4.2 | 0.24–0.28 | 97.1–98.9% |

**Scored against the rules.**
- **P1 (slower) holds, barely.** Low-vel's steady flat velocity is below
  v9, v10 and v14 in 5/5 seeds each. Its pre-push velocity is below v9 and
  v10 in 5/5 and below v14 in 4/5. The margin is only about 0.03–0.10 m/s
  (3–10%). Every policy walks at roughly the 1 m/s target.
- **P2 (lower speed predicts survival) fails.** The correlation between
  pre-push velocity and survival is negative in only 2/5 seeds for v9 and
  2/5 for v10. Where it is large it is *positive* (v9 seeds 21 and 23:
  r = 0.21 and 0.23; v10 seed 24: r = 0.29). Within a policy, the slower
  pushes survive no better and are often worse off.
- **P3 (matched comparison) refutes it.** The velocity distributions
  overlap almost entirely (92% and 96% of pushes fall in shared bins), so
  matching was testable.
  - Against v10: low-vel's survival advantage is 2.3 points raw and
    2.7 points matched on pre-push velocity, with a 95% interval of
    [0.9, 4.5] points. Matching does not shrink it at all.
  - Against v9: 2.3 points raw and 1.9 points matched, with an interval of
    [−0.03, 3.7]. 82% of the advantage remains.

**Verdict: H-slow is refuted.** By the pre-registered rule, the v10 matched
advantage keeps more than half the raw advantage with an interval above 0.
Low-vel is slightly slower, but that is not why it survives pushes better.

**What actually differs: cadence, not speed.** Low-vel takes 6.2–6.9 steps
per second at 0.14–0.16 m per step. The clipped-linear family takes
3.7–4.5 steps per second at 0.23–0.30 m. That is about 60% more frequent
touchdowns at about 55% of the step length, at nearly the same speed: a
short, quick shuffle.

More frequent foot placement gives more chances to catch a lateral push.
That is a plausible mechanism, but **it is not tested here**, and v14 shows
cadence is not necessary. v14 steps at v9's cadence and survives pushes
best (97–99% per push).

**Note on scale.** The per-push survival gap is small: about 2 points per
push. The episode-level gap (45% against 60–67% falls at 180 N) builds up
over about six pushes per episode. Part of low-vel's episode-level
difference also comes from falls between pushes, the same failure that
gives it 35% falls on flat ground. Push survival is conditional on
reaching the push, so low-vel's pushed episodes are a survivor subset, as
pre-registered.

**Decision.** No standing changes. The "slower, lower-energy gait"
reading in the 2026-11-28 rescore entry is withdrawn. If push robustness
from cadence is worth pursuing, pre-register it first. A cadence-matched
comparison or a cadence-shaping arm on v14 would test it directly.

## 2026-11-28 — Does Cadence Explain Low-Velocity's Push Survival? (pre-registration)

**Hypothesis (H-cadence).** Low-vel survives 180 N lateral pushes better
than v9 and v10 because it steps more often. More frequent foot placement
gives more chances to catch a push. The previous entry found cadence, not
speed, to be the large difference: about 6.5 steps per second against
about 4. It left this mechanism untested.

**Data.** This reuses the existing `docs/experiments/gait_speed_2026-11-28/`
records: four policies, push_180, seeds 21–25, 100 paired episodes each. No
new rollouts. **Disclosure:** the per-seed mean cadence and per-push
survival of each policy are already in that summary. The within-policy
relation between an episode's cadence and its pushes' survival has not
been computed or looked at.

**Measures.**
- **Episode cadence:** touchdowns of either foot per second over the
  union of the 60-step windows before each push the episode reached
  (steps 60–119, 180–239, …).
  - Those windows end at the push and start at least 60 steps after the
    previous one, so they leave out the stepping that a push itself
    triggers.
  - Episodes with no push are dropped.
- **Per-push survival:** no fall within 60 steps of the push, as before.
  Each push is one observation and carries its episode's cadence.

**Statistics.** For each policy and seed, take the point-biserial
correlation r between episode cadence and per-push survival. For each
policy, also pool the five seeds:
- centre cadence on each seed's mean so that seed differences do not
  drive r;
- get a 95% cluster bootstrap over episodes, resampled within seed
  (2,000 draws).

Also report:
- the survival difference between the top and bottom thirds of cadence
  within each policy;
- the within-policy cadence SD;
- as a secondary check, the same r after removing pre-push velocity
  (partial correlation).

**Decision rules (low-vel, v9 and v10; v14 is reported, not scored).**
- **Holds** if, for all three:
  - the pooled interval lies entirely above 0, and
  - per-seed r is above 0 in at least 4/5 seeds.
- **Refuted** if, for at least two of the three, the pooled point
  estimate is at or below 0.
- **Inconclusive** otherwise.

**Limits stated in advance.**
- "Holds" would show only that cadence goes with push survival *within*
  a policy. Low-vel's cadence (6.2–6.9 Hz) does not overlap the
  clipped-linear family's (3.7–4.5 Hz), so cadence cannot be matched
  *between* policies. A causal test needs an intervention on cadence.
- Stumbling before a fall can raise cadence and lower survival at the
  same time, which biases r downward.
- Pushed episodes are a survivor subset.

## 2026-11-28 — Cadence Test Of Low-Velocity's Push Survival: Result (inconclusive)

Scores the H-cadence pre-registration above (commit c7b5456) on the existing
`docs/experiments/gait_speed_2026-11-28/` records. Output is
`cadence_summary.json`; run it with `scripts/walker_gait_speed.py --analyse
<dir> --cadence`.

| Policy | Episode cadence, mean (SD) by seed (Hz) | r > 0 seeds | Pooled r [95% CI] | Partial r (given velocity) | Top − bottom third survival |
|---|---|---|---|---|---|
| low-vel | 6.1–6.7 (0.66–0.99) | 4/5 | 0.074 [0.024, 0.125] | 0.073 | +1.9 pts |
| v9 | 3.7–3.9 (0.36–0.51) | 4/5 | 0.046 [−0.022, 0.118] | 0.045 | +2.4 pts |
| v10 | 3.7–4.5 (0.42–0.53) | 4/5 | 0.033 [−0.021, 0.088] | 0.039 | +0.9 pts |
| v14 (not scored) | 3.9–4.2 (0.31–0.41) | 2/5 | 0.006 [−0.059, 0.071] | 0.006 | +0.5 pts |

There are 74–100 pushed episodes and 344–548 pushes per policy and seed.

**Scored against the rules.**
- Low-vel meets the "holds" bar: its interval is above 0 and r is positive
  in 4/5 seeds.
- v9 and v10 are positive in 4/5 seeds, but their pooled intervals include
  0. So "holds" fails.
- No scored policy has a pooled estimate at or below 0, so "refuted" fails
  too.

**Verdict: inconclusive.** Every effect is small. Episodes that step faster
survive pushes slightly more often within the three scored policies. The
correlations are 0.03–0.07, which is 1–2 points of per-push survival
between the top and bottom thirds of cadence. Removing pre-push velocity
leaves r unchanged, so this is not the speed effect in disguise.

**Exploratory, not pre-registered.** I fitted a linear survival-on-cadence
slope with seed-centred cadence and the same cluster bootstrap:

| Policy | Slope (points per Hz) [95% CI] |
|---|---|
| low-vel | 2.1 [0.7, 3.7] |
| v9 | 3.4 [−1.6, 8.8] |
| v10 | 2.1 [−1.4, 5.7] |
| v14 | 0.3 [−2.7, 3.3] |

Scaled to the roughly 2.5 Hz gap between low-vel and the clipped-linear
family, those slopes give 5–9 points. That is more than low-vel's actual
per-push advantage of about 2.3 points. So within-policy cadence effects
of this size *could* account for the gap. But this means extrapolating a
slope beyond the cadence range each policy actually covers, and the v9 and
v10 intervals reach below 0. It is consistency, not evidence.

**v14 counts against cadence as the main lever.** v14 has the best push
survival (97–99% per push) at v9's cadence, and survival is flat in its
cadence. Whatever v14 learned under push training, it was not to step
faster.

**Decision.** No standing changes. Cadence stays a candidate mechanism for
low-vel's push survival, unconfirmed. Observational data cannot settle it:
the policies' cadences do not overlap, and the within-policy effects are
near the noise floor at 500 episodes per policy. The next step would be an
intervention: a cadence-shaping arm, for example a touchdown-rate target,
continued from v9 or v14 and evaluated on push_180. Pre-register it before
running.

## 2026-11-29 — v16 Cadence-Shaping Continuation From v14 (pre-registration)

**Hypothesis (H-cadence-shaping).** Making v14 step at low-vel's cadence
(about 6.5 touchdowns per second instead of 3.9–4.2) lowers its 180 N push
falls. This is the intervention the 2026-11-28 cadence test called for:
observational data could not settle cadence, because the policies' cadences
do not overlap.

**Prior, stated before training.** I expect this to be refuted or
inconclusive.
- v14 is the policy with the least support for the mechanism. Its push
  survival does not change with its own cadence: r = 0.006, and the
  exploratory slope is 0.3 points per Hz [−2.7, 3.3].
- The test can only detect a large effect (see Power below).

**How the target is set.** The existing `touchdown_rate` term cannot
express a target, because it is one-sided. It only charges touchdowns that
arrive closer together than `1 / (2 * max_cycle_frequency_hz)`.

The term that sets cadence in v14 is the gait phase clock:
- `phase_contact` pays the policy for matching a periodic anti-phase contact
  schedule.
- The schedule's period, `gait.cycle_period_s`, fixes the reference
  touchdown rate at `2 / cycle_period_s`.

Moving the period is therefore the touchdown-rate target. It is a config
change only, with no new reward code.

**Intervention.** [`walker_reward_v16_cadence_continuation`](../src/rl_framework/configs/experiments/walker_reward_v16_cadence_continuation.yaml)
is the v14 config with three changes:
- the experiment name;
- `gait.cycle_period_s` 0.55 → **0.31 s**, which moves the reference
  cadence from 3.64 to 6.45 touchdowns/s;
- `reward.max_cycle_frequency_hz` 2.5 → **4.5**.
  - The old cap, 5 touchdowns/s, would penalise the new target.
  - The new cap is 9 touchdowns/s, about 1.4× the reference rate. v14's
    cap was 1.375× its reference rate.

Everything else stays at v14's settings:
- push_180 training terrain;
- `stance_duty` 0.6;
- all reward weights, including the `touchdown_rate` weight of 1.0;
- physics, observations and termination;
- PPO hyperparameters;
- the checkpoint's normalizer.

The observation shape is unchanged (37). The phase input only advances
faster.

Training:
- 5M steps, seeds 21–25, 24 envs, seeds run sequentially.
- Each seed starts from its own v14 `final_model.zip`.
- Launch command:

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUNBUFFERED=1 python -m rl_framework.cli.main multi-seed --config-name walker_reward_v16_cadence_continuation --seeds 21,22,23,24,25 --max-workers 1 --resume outputs/walker_reward_v14_push_continuation/seed_{seed}/checkpoints/final_model.zip
```

Frozen v14 checkpoints for seeds 21–25 (first 16 hex digits of the
`final_model.zip` SHA-256):
- 21: `dcc805f0225834b0`
- 22: `c06c1e47c14262d4`
- 23: `5e38e06b8f3c904f`
- 24: `56f540dac2c3985c`
- 25: `99e3ffdb96e44f1c`

**Disclosure: a sanity check before registering.** This is not a result. I
loaded frozen v14 seed 21 under the v16 config, with no training, and ran
5 stochastic flat episodes.
- v14 follows the faster clock immediately: cadence went from 4.0 to 6.0 Hz.
- Its phase-contact match fell from 0.80 to 0.56.
- It fell in 3 of 5 episodes, against 0 of 5 under its own clock.

So the clock alone moves cadence. What the 5M steps must do is make the
faster gait stable.

**Evaluation.** The evaluator is frozen before training: `v16` was added to
`scripts/walker_v14_evaluation.py` and `scripts/walker_gait_speed.py` in the
commit that registers this entry.
- Frozen v14 and v16 are evaluated in the same run with
  `--policies v14,v16`.
- Both scripts use 100 stochastic episodes per seed and condition, on the
  registered episode seeds `seed..seed+99`.
- These are the same episodes as v14's 2026-11-27 evaluation, so frozen
  v14 must reproduce its registered counts:
  - push_180 falls: 26, 27, 21, 29, 28
  - flat falls: 12, 5, 6, 8, 3
- If any count differs, the run is broken. Fix it before scoring.
- Cadence uses `walker_gait_speed.py`'s steady-window measure: touchdowns of
  either foot per second, from step 120 up to 30 steps before a fall.
  Episodes with fewer than 60 such steps are dropped. A seed's cadence is
  the mean over its episodes.
- Outputs go to `docs/experiments/v16_cadence_<date>/`.

**Decision rules.**

1. **Manipulation check (gate).** v16's mean flat cadence must be at least
   **5.5 Hz** in at least 4/5 seeds.
   - If it fails, the test is **void**. There is no verdict on
     H-cadence-shaping, v14 is retained, and retention is reported only.
   - The next step would then be a dedicated two-sided touchdown-rate term,
     pre-registered separately.
2. **Primary: push_180 falls.** A seed is a win when v16's Wilson 95% fall
   interval lies entirely below frozen v14's.
   - 4–5 wins: H-cadence-shaping **holds**.
   - 0–1 wins: **refuted**.
   - 2–3 wins: **inconclusive**.
3. **Retention: flat.** In at least 4/5 seeds, v16 must have:
   - no more than 10 percentage points more falls than frozen v14, and
   - flat displacement at least 90% of v14's.
4. **Adopt v16** only if the gate passes, the primary holds and retention
   passes. Otherwise retain v14.
5. **Attribution (conditional).** Adoption tests the continuation as a
   package. If the primary holds, a control is run before any claim that
   cadence is the cause:
   - Continue v14 for the same 5M steps with its config unchanged.
   - Evaluate it the same way.
   - Cadence is credited only if v16 beats that control under the primary
     rule in 4–5 seeds. Otherwise the gain is attributed to extra push
     training, and the mechanism stays open.
   - The control is not run if the primary does not hold.

**Reported, not scored.**
- Cadence and step length on both conditions.
- Per-push 60-step survival.
- The held-out push conditions (240 N, 90-step timing).
- Uneven and obstacles.
- Flat return.
- The pooled paired fall difference on push_180, with a 95% bootstrap
  interval over episodes within each seed. The 500 episodes are paired by
  seed, so this is more sensitive than the per-seed rule. It informs how an
  inconclusive result is read but cannot change the verdict.

**Power, stated in advance.** v14 falls in 21–29% of push_180 episodes.
For a win, v16 needs at most these falls out of 100:

| Seed | 21 | 22 | 23 | 24 | 25 |
|---|---:|---:|---:|---:|---:|
| Win needs ≤ | 10 | 11 | 7 | 13 | 12 |

That is a cut of roughly 14–16 points per seed. The 2026-11-28 slopes put a
plausible cadence effect at about 2–9 points per push before compounding, so
a real but moderate effect can come out inconclusive.

**Limits.**
- Shortening the cycle also shortens each phase window:
  - double support per step, 55 → 31 ms;
  - swing, 0.22 → 0.12 s.
  These shorter windows are part of the package and are not separated
  from cadence itself.
- The schedule fixes anti-phase ordering. Low-vel reaches its cadence
  without a clock, so v16 reproduces low-vel's rate, not its gait.
- The episode seeds overlap with training, as in v14.
- The frozen v14 checkpoints live only under the gitignored `outputs/`.
  The hashes above identify them, but they are not backed up.

Training has not started.

## 2026-11-30 — v16 Cadence-Shaping Continuation: Result (inconclusive; v14 retained)

**Verdict under the registered rules.**
- Gate: **passes** (5/5).
- Primary: **inconclusive**, with 3/5 wins.
- Retention: **passes**.
- Decision: **v14 is retained**. v16 is not adopted, and the conditional
  attribution control is not run, as rule 5 specifies.

All five seeds moved the same way, and by more than the prior expected.
Every seed fell less under the 180 N push. The two misses, seeds 22 and 23,
halved their falls but did not separate their Wilson intervals from v14's.

**Provenance.**
- The 2026-11-29 entry's training command ran at 5M steps per seed. It
  finished 2026-11-30T03:56Z with exit 0; see `training_launch.txt`.
- The evaluation ran at commit e3fce9a with `--policies v14,v16`, from
  04:03 to 04:32Z, rc 0.
- The scorer, `scripts/walker_v16_score.py`, was committed (5acaace) before
  any v16 result existed and was not changed afterwards.
- Frozen v14 reproduced its registered counts exactly:
  - push_180 falls: 26, 27, 21, 29, 28
  - flat falls: 12, 5, 6, 8, 3
- The two recorders agree on every fall count.
- The frozen v14 checkpoints are now backed up outside `outputs/`, with
  hashes verified (see `training_launch.txt`). This supersedes the
  pre-registration's "not backed up" limit.

**Per seed** (falls out of 100; `*` marks a v16 Wilson interval entirely
below v14's):

| Seed | Flat cadence (Hz) | push_180 falls | Win needs ≤ | Flat falls | Flat displacement (m) |
|---|---|---|---:|---|---|
| 21 | 4.08 → 6.33 | 26 → **1*** | 10 | 12 → 0 | 12.58 → 14.31 |
| 22 | 3.95 → 6.39 | 27 → 13 | 11 | 5 → 1 | 13.22 → 14.55 |
| 23 | 4.12 → 6.32 | 21 → 11 | 7 | 6 → 2 | 12.64 → 13.78 |
| 24 | 4.16 → 6.36 | 29 → **8*** | 13 | 8 → 5 | 12.33 → 13.36 |
| 25 | 3.88 → 6.43 | 28 → **0*** | 12 | 3 → 0 | 13.62 → 14.94 |

- **Gate.** v16's flat cadence is 6.32–6.43 Hz, at or above 5.5 Hz in 5/5
  seeds. The 5M steps made the faster clock stable: v16 falls on flat less
  than v14 in every seed. The untrained sanity check had fallen in 3/5.
- **Retention.** Flat falls dropped in every seed, and displacement rose by
  8–14%. Both criteria hold in 5/5 seeds.

**Reported, not scored.**
- **Pooled paired fall difference (v16 − v14), 500 paired episodes,**
  bootstrapped within seed:
  - push_180: **−19.6 points [−24.0, −15.2]**
  - flat: −5.2 points [−7.8, −2.8]
- **Gait.**
  - Step length shortened from 0.24–0.28 m to 0.17–0.18 m.
  - Steady velocity rose by 0.06–0.10 m/s, to 1.08–1.16 m/s.
  - push_180 cadence matches flat (6.28–6.42 Hz).
- **Per-push 60-step survival** on push_180 rose from 0.971–0.989 to
  0.991–1.000.
- **Held-out pushes.**
  - push_strong (240 N): lower in 5/5 seeds, separated in 5/5. Falls went
    from 59/67/68/64/67 to 29/33/39/29/8.
  - push_timing: lower in 5/5 seeds, separated in 4/5. Falls went from
    36/35/26/41/36 to 4/12/12/14/3.
- **Uneven terrain: mixed.** Falls went 68 → 13, 22 → 23, 26 → 21,
  60 → 43, and 50 → **91**.
- **Obstacles.**
  - 2 cm: lower in 4/5 seeds. Seed 25 went 98 → 100.
  - 3 cm and 10 cm: both policies stay at 93–100 falls, so v16 does not
    unlock obstacles.
- **Forced-lift probe at dose 0.4: mixed.** Falls went 17 → 33, 15 → 11,
  22 → 14, 41 → 35, and 44 → **95**.
- **Return.** Flat return rose in every seed, from 1145–1309 to 1317–1601.
- **Seed 25** has the best push results (0/100 on push_180, 8 on
  push_strong), but it is the worst seed on uneven terrain and the
  forced-lift probe. Its gait is specialised, not uniformly more robust.

**Reading.** The primary rule was built to need a cut of about 14–16
points in each seed. v16 cut by 25, 14, 10, 21 and 28 points. The pooled
paired interval excludes zero by a wide margin. By the pre-registration,
it cannot turn an inconclusive result into a holding one.

Two reasons for caution remain:
1. **Attribution is open, whatever the verdict.** v16 had 5M more push_180
   training steps than frozen v14. Without the unchanged-v14 continuation,
   none of the gain can be credited to cadence. Some of it may come only
   from extra training.
2. **Specialisation.** Push and flat robustness improve together, while
   uneven terrain and the forced-lift probe regress badly in seed 25. This
   matches a gait tuned to the training terrain, not a general robustness
   gain.

The prior, "refuted or inconclusive", was right on the verdict and wrong
on size. The measured effect is larger than the 2026-11-28 slopes
suggested. Refuted is ruled out: no seed got worse.

**Next step (not pre-registered here).** To settle attribution, run the
unchanged-v14 5M continuation from the same frozen checkpoints and compare
it with v16 under the primary rule. Pre-register it separately before
training. A repeat of the primary on fresh episode seeds would be a
second, independent test of H-cadence-shaping. It must be registered as
such, not counted as a re-scoring of this one.

Records: `docs/experiments/v16_cadence_2026-11-29/` (`scores.json`, per-seed
`eval_seed_*.json.gz` and `gait_seed_*.json.gz`, logs, `README.md`).

## 2026-11-30 — v16 Attribution Control: Unchanged-v14 Continuation (pre-registration)

**Question (H-attribution).** v16 cut push_180 falls by 19.6 points
[−24.0, −15.2] against frozen v14 (2026-11-30 result). Does the cadence
change cause that gain? The alternative is the 5M extra push_180 training
steps that v16 also received.

This test cannot change the v16 verdict, which stays inconclusive with v14
retained. The 2026-11-29 rule 5 ran this control only if v16's primary
held, which it did not. So this is a separate follow-up, registered on its
own.

**Prior, stated before training.** I expect extra training alone to recover
some of the gain, but not most of it. v14 had already had 5M push_180
steps. My point guess for the control is 5–10 points fewer push_180 falls
than frozen v14, which would leave v16 − control near −10 to −15. Credited
is the most likely verdict, and inconclusive the main alternative.

**Arm.** [`walker_reward_v14_push_control_continuation`](../src/rl_framework/configs/experiments/walker_reward_v14_push_control_continuation.yaml)
is v14's config with only its header and experiment name changed. The
resolved configs are identical apart from the name.
- The separate name keeps the run out of v14's output directory, so the
  frozen checkpoints it resumes from are never overwritten.
- Training matches v16 except for the clock: 5M steps, seeds 21–25, 24
  envs, seeds run sequentially.
- Each seed resumes from the same frozen v14 `final_model.zip` that v16
  resumed from. The hashes are in the 2026-11-29 entry, and the files are
  backed up outside `outputs/`.
- Launch command:

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUNBUFFERED=1 python -m rl_framework.cli.main multi-seed --config-name walker_reward_v14_push_control_continuation --seeds 21,22,23,24,25 --max-workers 1 --resume outputs/walker_reward_v14_push_continuation/seed_{seed}/checkpoints/final_model.zip
```

The v16 checkpoints are now backed up too, at
`~/checkpoint_backups/MLenvironment/walker_reward_v16_cadence_continuation/`,
read-only with `SHA256SUMS`. All ten files match the hashes in v16's
evaluation records. First 16 hex digits of each `final_model.zip`:
- 21: `3850c8828f18bad2`
- 22: `d187257b7fcc4529`
- 23: `c7a05dbc844b8325`
- 24: `8b0329a1f2ad6007`
- 25: `eb7282bdd2eb8e56`

**Evaluation.** The evaluator and scorer are frozen in the commit that
registers this entry.
- `v14ctl` is added to `scripts/walker_v14_evaluation.py`, which
  `walker_gait_speed.py` shares.
- The scorer is `scripts/walker_v16_control_score.py`. It was smoke-tested
  on two stand-ins, built from the v16 records by copying v14 or v16 into
  the `v14ctl` slot. Those stand-ins scored credited and void, as
  intended.

For each seed s in 21–25, run:
- `walker_v14_evaluation.py --seed s --policies v14,v16,v14ctl`, then
  `gzip -n` the output;
- `walker_gait_speed.py --seed s --policies v14,v16,v14ctl`.

Episode seeds and counts match the 2026-11-29 run: 100 stochastic episodes
on `seed..seed+99`. Outputs go to `docs/experiments/v16_control_<date>/`.

The scorer refuses to score unless all of these hold:
- frozen v14 reproduces push_180 falls 26/27/21/29/28 and flat falls
  12/5/6/8/3;
- v16 reproduces push_180 falls 1/13/11/8/0 and flat falls 0/1/2/5/0, from
  the checkpoints listed above;
- the two recorders agree on every fall count.

**Why the primary is pooled, not per seed (a deviation from the 2026-11-29
sketch).** Rule 5 of the v16 entry sketched the per-seed Wilson rule:
v16's interval entirely below the control's, in 4–5 seeds. v16's counts are
now known. Under that rule, v16 wins a seed only if the control falls at
least this often:

| Seed | 21 | 22 | 23 | 24 | 25 |
|---|---:|---:|---:|---:|---:|
| v16 push_180 falls | 1 | 13 | 11 | 8 | 0 |
| Control must fall ≥ | 10 | 29 | 27 | 22 | 8 |
| Frozen v14 fell | 26 | 27 | 21 | 29 | 28 |

In seeds 22 and 23, the control would have to fall more than frozen v14.
So 4/5 is nearly unreachable unless extra training makes v14 worse. The
rule would almost always fail to credit cadence, whatever the truth.

The primary is therefore the paired comparison over all 500 episodes. The
2026-11-30 result showed it resolves about ±4.4 points. The rules were
chosen knowing v16's counts but not the control's.

**Decision rules.**

1. **Gate (separation).** The control's mean flat cadence must be at most
   **4.5 Hz** in at least 4/5 seeds. Frozen v14 runs at 3.88–4.16 Hz.
   - If the gate fails, the test is **void**. The control would have drifted
     toward v16's cadence and would no longer isolate it.
   - Cadence uses the same steady-window measure as the v16 gate.
2. **Primary.** D is the pooled paired push_180 fall difference, v16 −
   control, in points. Its 95% bootstrap interval comes from 2000 draws
   (rng seed 0) that resample episodes within each seed, jointly for all
   three policies.
   - **Cadence credited:** the interval lies entirely below **−5 points**,
     and v16 falls less than the control in at least 4/5 seeds.
   - **Refuted:** the interval lies entirely above −5 points. Extra push
     training then explains all but at most 5 of v16's 19.6 points.
   - **Inconclusive:** anything else.
3. **What follows.** Adoption is not retested here; v14 stays the adopted
   policy either way.
   - **Credited:** cadence becomes a supported push-robustness mechanism.
     Adopting v16 would then need its own registered test on fresh episode
     seeds, judged on push_180 and on the uneven and forced-lift
     regressions.
   - **Refuted:** v16's gain is credited to extra training. Whether the
     control should replace v14 is a separate registered question.

**Reported, not scored.**
- The share of v16's gain that the control does not reach,
  (control − v16) / (v14 − v16), pooled, with the same bootstrap.
- The control vs frozen v14 on push_180 and flat, pooled and per seed with
  Wilson intervals.
- Flat D.
- Cadence and step length on both conditions.
- Held-out pushes, uneven terrain, obstacles, and the forced-lift probe.
  This shows whether v16's uneven and forced-lift regressions (seed 25:
  91 and 95 falls) also come from extra training.
- Displacement and return.

**Power, stated in advance.**
- The interval half-width is about 4.4 points.
- **Credited** needs D at about −9.5 or lower: the control can cut push_180
  falls by at most about 10 of v16's 19.6 points.
- **Refuted** needs D at about −0.6 or higher: the control must match v16
  almost exactly.
- A control landing between those, cutting roughly 10–19 points, is
  inconclusive. That band is wide.

**Limits.**
- There is one training run per arm per seed. The bootstrap covers episode
  noise, not run-to-run training noise. A control run that is lucky or
  unlucky is part of D.
- Shortening the clock also shortens the double-support and swing windows,
  as the v16 entry noted. "Cadence credited" means credit for the clock
  change as a package.
- The episode seeds overlap with training, as in v14 and v16.
- v16's counts were known when the rules were chosen (see above).

Training has not started.

## 2026-11-30 — v16 Attribution Control: Result (cadence credited)

**Verdict under the registered rules.**
- Gate: **passes** (5/5).
- Primary: **cadence credited**. D = v16 − control = **−16.6 points
  [−21.0, −12.6]** on push_180. The interval lies entirely below −5, and
  v16 falls less than the control in 5/5 seeds.
- Extra push training alone does not explain v16's gain. The change from
  the 0.55 s to the 0.31 s clock does, taken as a package with its shorter
  double-support and swing windows.
- v14 stays the adopted policy. Under the registration, adopting v16 needs
  its own test on fresh episode seeds.

**Provenance.**
- Training used the registered command. It finished 2026-11-30T18:52Z with
  exit 0 in all five seeds (see `training_launch.txt`).
- The control checkpoints are backed up read-only at
  `~/checkpoint_backups/MLenvironment/walker_reward_v14_push_control_continuation/`.
- The evaluation ran at commit 32adaab with `--policies v14,v16,v14ctl`,
  from 18:53 to 19:36Z, rc 0.
- The scorer, `scripts/walker_v16_control_score.py`, was committed with the
  pre-registration (0e8303b) and not changed afterwards.
- Frozen v14 and v16 reproduced their registered counts:
  - v14 push_180 falls 26/27/21/29/28 and flat 12/5/6/8/3;
  - v16 push_180 falls 1/13/11/8/0 and flat 0/1/2/5/0.
- v16's checkpoint hashes matched the registered prefixes, and the two
  recorders agree on every fall count.

**Per seed** (push_180 falls out of 100; `*` marks a v16 Wilson interval
entirely below the control's, reported only):

| Seed | Flat cadence, control (Hz) | v14 | v16 | Control | Control − v14 |
|---|---:|---:|---:|---:|---:|
| 21 | 3.91 | 26 | 1 | 21* | −5 |
| 22 | 3.84 | 27 | 13 | 21 | −6 |
| 23 | 4.06 | 21 | 11 | **46*** | **+25** |
| 24 | 4.15 | 29 | 8 | 19 | −10 |
| 25 | 3.80 | 28 | 0 | 9* | −19 |

- **Gate.** The control's flat cadence stayed at 3.80–4.15 Hz, at or below
  4.5 Hz in 5/5 seeds. Its step length stayed long, at 0.25–0.29 m, against
  v16's 0.17–0.18 m. The arms differ in cadence as intended.

**Reported, not scored.**
- **Pooled push_180:**
  - control − v14 is −3.0 points [−8.2, +2.0]. Extra training alone gives
    no measurable pooled gain.
  - The share of v16's gain the control does not reach is
    **0.85 [0.63, 1.13]**.
- **Training variance is large.** Per seed, control − v14 ranges from −19
  to +25 points. Seed 23's control got much worse, falling in 46 episodes
  against v14's 21.
- **Leave-one-seed-out D** (exploratory, not registered): −15.7, −18.8,
  **−12.0** (without seed 23), −18.0 and −18.5. No single seed carries the
  verdict.
- **Pooled flat:**
  - v16 − control: −2.6 [−4.8, −0.6]
  - control − v14: −2.6 [−5.4, +0.2]
- **Held-out pushes.**
  - push_strong (240 N): v16 is below the control in 5/5 seeds (Wilson
    separated in 5/5). Falls went from control 62/58/72/66/38 to v16
    29/33/39/29/8.
  - push_timing: v16 is lower in 5/5 seeds, Wilson separated in 3/5.
- **Uneven terrain: mixed.**
  - The control fell 47/28/59/26/31 times; v16 fell 13/23/21/43/91.
  - v16's seed 25 regression, 91 falls, does **not** appear in the
    control's seed 25 (31). The same holds for the forced-lift probe at
    dose 0.4: v16 fell 95 times, the control 15.
  - So seed 25's specialisation comes with the cadence change, not with
    extra training.
- **Forced-lift probe at dose 0.4.** The control fell 24/15/33/53/15
  times; v16 fell 33/11/14/35/95.
- **Speed.**
  - The control's flat displacement (12.64–13.93 m) and steady velocity
    (1.03–1.11 m/s) are close to v14's.
  - v16 stays faster, at 13.36–14.94 m and 1.08–1.16 m/s.
  - v16's flat return is higher than the control's in 5/5 seeds.

**Reading.** The prior expected credited, with the control 5–10 points
better than v14. The verdict matched. The control did slightly less than
expected: −3.0 pooled, and a large regression in one seed.

The clock change accounts for most of v16's push_180 gain, at least 0.63
on the bootstrap interval. It also carries the held-out push gains, which
argues against the gain being learning of the training schedule alone.

It does not transfer uniformly. Seed 25 trades away uneven-terrain and
forced-lift robustness. That trade is part of the cadence package, not of
the extra training.

The 2026-11-28 observational slopes, 2–9 points per push before
compounding, understated the size of the intervention. Shaping cadence is
a stronger lever than within-policy cadence variation suggested.

**Limits.**
- There is one training run per arm per seed. Seed 23 shows that
  run-to-run variance is of the same order as the effect in a single seed.
  The pooled verdict and the leave-one-out check are what carry it.
- "Cadence" means the clock change as a package: it also shortens the
  double-support window (55 → 31 ms) and swing (0.22 → 0.12 s).
- The episode seeds overlap with training. v16's counts were known when the
  rules were set, as disclosed in the pre-registration.

**Next step (pre-register first).** Run an adoption test of v16 against
v14 on fresh episode seeds. Judge it on push_180, with explicit retention
criteria for uneven terrain and the forced-lift probe. Seed 25 shows these
can regress badly.

Records: `docs/experiments/v16_control_2026-11-30/` (`scores.json`, per-seed
`eval_seed_*.json.gz` and `gait_seed_*.json.gz`, logs, `README.md`).

## 2026-11-30 — v16 Adoption Test on Fresh Episode Seeds (pre-registration)

**Question.** Should v16 replace frozen v14 as the adopted walker policy?

The attribution control (previous entry) credited v16's push_180 gain to the
clock change. Two problems remain:
- Every v16 number so far comes from episode seeds `seed..seed+99`. Those
  seeds have been used by every registered walker evaluation since
  2026-11-27, and they overlap the first training episodes.
- v16 seed 25 collapsed on uneven terrain (91 falls against v14's 50) and on
  the forced-lift probe (95 against 44). The original v16 retention rule
  checked only flat ground, so it could not catch this.

This test settles adoption on episodes no earlier run has seen, with explicit
retention criteria for both failure modes. Nothing is trained. The arms are
the existing checkpoints:
- frozen v14, `final_model.zip` hash prefixes `dcc805f0225834b0`,
  `c06c1e47c14262d4`, `5e38e06b8f3c904f`, `56f540dac2c3985c`,
  `99e3ffdb96e44f1c`;
- v16, hash prefixes `3850c8828f18bad2`, `d187257b7fcc4529`,
  `c7a05dbc844b8325`, `8b0329a1f2ad6007`, `eb7282bdd2eb8e56`.

Both sets are backed up read-only under `~/checkpoint_backups/MLenvironment/`.

**Prior, stated before evaluation.**
- I expect the primary to **hold**. The push_180 gain was −19.6 points
  [−24.0, −15.2] on the old episodes and is consistent across all three
  held-out push conditions. Nothing in it looks episode-specific.
- I expect adoption to **fail on retention**, through seed 25's uneven and
  forced-lift collapse. Both looked like properties of the checkpoint, not of
  the episodes: the control's seed 25, trained from the same start, does not
  show them. I would put adoption at roughly 15%.
- The test is still worth running. It turns "seed 25 looks specialised" into
  a registered finding on unseen episodes, and the next intervention depends
  on it (see "What follows").

**Episodes.**
- 200 stochastic episodes per condition per seed, with episode seeds
  `2_000_000 + 1000·s` to `2_000_000 + 1000·s + 199` for training seed s.
  For seed 21 that is 2,021,000–2,021,199.
- These seeds are disjoint from:
  - the training resets, which start at the training seed plus the worker
    rank, so 21–44;
  - the best-model evaluation, which starts at 1,000,000 for 20 episodes;
  - every earlier registered evaluation, which used 21–124.
- Policy sampling noise is reseeded from the same base, so the action noise
  is fresh too.
- 200 episodes, not 100, because the retention criteria need tighter
  intervals on uneven terrain and the forced-lift probe than push_180 does.

**Evaluation.** Two changes are frozen in the commit that registers this
entry:
- `--episode-seed-base` is added to `scripts/walker_v14_evaluation.py` and
  `scripts/walker_gait_speed.py`.
  - The default is unchanged. A 2-episode run on the default path reproduced
    the registered seed-25 v14 episodes exactly (flat, push_180, uneven).
  - A 2-episode run on fresh seeds confirmed that both recorders log the same
    episodes (2,025,000 and 2,025,001).
- `scripts/walker_v16_adoption_score.py` is the scorer.

For each seed s in 21–25, run:
- `walker_v14_evaluation.py --seed s --policies v14,v16 --episodes 200
  --episode-seed-base <2000000+1000·s>`, then `gzip -n` the output;
- `walker_gait_speed.py` with the same arguments.

Outputs go to `docs/experiments/v16_adoption_<date>/`. The scorer refuses to
score unless all of these hold:
- the episode bases and counts are as registered;
- both policies' checkpoints match the hash prefixes above;
- the recorders saw the same files and episode seeds and agree on every flat
  and push_180 fall.

**Decision rules.** Every pooled statistic is v16 − v14 in points over
1,000 paired episodes. Its 95% interval comes from 2000 bootstrap draws
(rng seed 0) that resample episodes within each seed.

1. **Primary (push_180).** Same form as the attribution control.
   - **Holds:** the interval lies entirely below **−5 points**, and v16 falls
     less than v14 in at least 4/5 seeds.
   - **Refuted:** the interval lies entirely above −5 points.
   - **Inconclusive:** anything else.
2. **Retention.** All three must pass.
   - **a. Flat.** In at least 4/5 seeds, v16 falls at most 10 points more
     than v14, and in at least 4/5 seeds v16's forward displacement is at
     least 90% of v14's. These are the original v16 criteria, unchanged.
   - **b. Uneven** (2.5 cm heightfield). The pooled interval's upper end is
     at most **+5 points**, and **no** seed has v16's Wilson fall interval
     entirely above v14's.
   - **c. Forced lift** (dose 0.4). The same two conditions as uneven.
3. **Adopt v16** only if the primary holds and all three retention checks
   pass. Otherwise v14 stays adopted.

The per-seed condition in b and c is deliberately strict. Adoption makes the
v16 recipe the base for later work. A recipe that collapses on a terrain in
one seed in five is not a safe base, however good its pooled number looks.

**Disclosed: these rules applied to the old episodes.** The rules were
written knowing the 2026-11-29 counts. Applied to those episodes (100 per
seed, `seed..seed+99`):
- primary: **holds**, at −19.6 [−24.0, −15.2] with 5/5 seeds;
- flat retention: passes, 5/5 and 5/5;
- uneven: pooled −7.0 [−12.4, −1.6], which passes, but seed 25 clearly
  regressed (50 → 91), so it **fails**;
- forced lift: pooled +9.8 [+4.8, +15.0], and seed 25 clearly regressed
  (44 → 95), so it **fails**;
- adopt: **no**.

So these rules would not adopt v16 on the evidence already in hand. The test
asks whether that holds on fresh episodes. I chose the criteria to match what
adoption should require, not to reach or avoid that answer. Requiring the
per-seed condition in only 4/5 seeds would let a known single-seed collapse
through. Dropping it would hide the collapse in the pool.

**Power, stated in advance.** Interval half-widths are scaled from the old
episodes to 1,000 per policy:
- push_180 about 3.1 points, so the primary holds if the true D is about −8
  or lower;
- uneven about 3.8 points and forced lift about 3.6 points. Non-inferiority
  therefore needs a pooled point estimate of about +1 or lower.

**What follows.**
- **Adopted:** v16 replaces v14 as the adopted walker policy. Frozen v14
  stays as the reference.
- **Primary holds, retention fails** (the expected outcome): v14 stays
  adopted. The cadence push gain is confirmed on unseen episodes. The next
  candidate is a cadence continuation that keeps terrain robustness, for
  example one that adds uneven terrain to the training mix. It needs its own
  pre-registration.
- **Primary does not hold:** v16's push gain did not replicate on fresh
  episodes. Record that, and reopen the attribution result, since it used
  the old episodes.

**Reported, not scored.**
- Per-seed falls with Wilson intervals on all eight transfer conditions and
  both forced-lift doses.
- Pooled flat D.
- Cadence and step length.
- Displacement and return.

**Limits.**
- These are fresh episodes, not fresh training runs. One checkpoint per arm
  per seed is evaluated. The bootstrap covers episode noise, not run-to-run
  training noise. The control's seed 23 showed that training noise is large.
- "Uneven" is the single registered 2.5 cm heightfield, and "forced lift" is
  the single registered dose-0.4 probe. Other terrains are reported only.
- The old-episode results were known when the rules were set (disclosed
  above).

Evaluation has not started.

## 2026-11-30 — v16 Adoption Test on Fresh Episode Seeds: Result (not adopted; v14 retained)

**Verdict under the registered rules.**
- Primary: **holds**. On push_180, v16 − v14 = **−21.4 points
  [−24.6, −18.4]**, with v16 falling less in 5/5 seeds.
- Retention fails on two of the three checks, uneven terrain and the
  forced-lift probe. So **v16 is not adopted, and v14 stays the adopted
  walker policy.**
- This is the outcome predicted in the pre-registration: the primary holds
  and retention fails through seed 25.

**Provenance.**
- The evaluation ran at registration commit e3333b0, from 21:17 to 22:15Z,
  rc 0.
- It recorded 200 episodes per condition per seed, starting at episode seed
  2,000,000 + 1000·s.
- The scorer's provenance check passed: episode bases and counts were as
  registered, all ten checkpoints matched the registered hash prefixes, and
  the two recorders agreed on files, episode seeds and every flat and
  push_180 fall.

**Per seed** (falls out of 200, v14 → v16; `*` marks a v16 Wilson interval
entirely below v14's, `!` one entirely above it):

| Seed | Flat cadence (Hz) | push_180 | Flat | Uneven | Forced lift 0.4 |
|---|---|---:|---:|---:|---:|
| 21 | 4.11 → 6.32 | 62 → 7* | 22 → 1* | 145 → 27* | 30 → **69!** |
| 22 | 3.94 → 6.39 | 47 → 18* | 7 → 2 | 48 → 54 | 27 → 38 |
| 23 | 4.19 → 6.33 | 55 → 12* | 16 → 7 | 65 → 36* | 48 → 37 |
| 24 | 4.14 → 6.34 | 56 → 20* | 18 → 3* | 127 → 95* | 71 → 56 |
| 25 | 3.87 → 6.43 | 54 → 3* | 5 → 2 | 91 → **192!** | 62 → **194!** |

**Rules, one by one.**
1. **Primary.** −21.4 [−24.6, −18.4], 5/5 seeds: **holds**. Wilson
   separation came in 5/5 seeds, against 3/5 on the old 100-episode test.
2. **Retention.**
   - **a. Flat:** passes, 5/5 seeds on falls and 5/5 on displacement. Pooled
     flat falls drop by 5.3 points [−7.0, −3.7].
   - **b. Uneven:** **fails**. The pooled change is −7.2 [−11.0, −3.7], which
     passes non-inferiority, but seed 25 clearly regresses: its interval is
     [0.92, 0.98] against v14's [0.39, 0.52].
   - **c. Forced lift at dose 0.4:** **fails** on both conditions.
     - The pooled change is +15.6 [+12.2, +18.9], well above +5.
     - Seed 25 regresses clearly, [0.94, 0.99] against [0.25, 0.38].
     - So does seed 21, [0.28, 0.41] against [0.11, 0.21]. On the old
       episodes seed 21 had pointed the same way (17 → 33) without Wilson
       separation.
3. **Adopt:** **no**.

**Reported, not scored.**
- **The push gain replicates on unseen episodes and is slightly larger:**
  −21.4 here against −19.6 on the old episodes. The held-out pushes agree:
  - push_strong goes from 132–144 falls to 22–71, separated in 5/5 seeds;
  - push_timing goes from 68–85 to 5–29, separated in 5/5.
- **Seed 25's collapse is a property of the checkpoint.** Fresh episodes
  reproduce it at twice the sample size: it falls in 96% of uneven episodes
  and 97% of forced-lift episodes. The attribution control showed it comes
  with the clock change, not with extra training.
- **Exploratory, not registered: leaving seed 25 out.**
  - Uneven pooled becomes about −21.6 points, from 385 to 212 falls over 800
    episodes.
  - Forced lift becomes about +3.0, from 176 to 200.
  - Forced lift would still fail on seed 21's clear regression.
  - So the failure is not seed 25 alone: forced lift is a weaker point of
    the shorter clock in general, and catastrophic in seed 25.
- **Forced lift without the lift (dose 0.0)** is flat-like, and v16 falls
  less there in 5/5 seeds (22/7/16/18/5 → 1/2/7/3/2). The dose-0.4 deficit
  is specific to forced early lift-off, where the short 0.12 s swing leaves
  less room to recover.
- **Gait.** v16's flat cadence is 6.32–6.43 Hz against v14's 3.87–4.19 Hz.
  Its step length is 0.17–0.18 m against 0.24–0.28 m. Its steady velocity is
  1.09–1.17 m/s against 1.01–1.07 m/s.
- **Flat displacement and return are higher for v16 in 5/5 seeds:**
  - displacement 13.67–14.90 m against 12.12–13.53 m;
  - return 1333–1591 against 1127–1323.
- **Obstacles.** At 2 cm, v16 is better in 3/5 seeds (separated) and worse
  in seed 25 (194 → 200). At 3 cm and 10 cm, both policies fail almost every
  episode.

**Reading.** The registered evidence now supports three claims:
- cadence (the clock-change package) is the main push-robustness lever:
  credited by the attribution control and replicated on unseen episodes;
- that package costs forced-lift robustness on average;
- in one seed in five, it produces a policy that cannot handle uneven
  terrain or a forced lift at all.

That makes v16 a better push specialist, not a better default. The prior
was right on every registered rule. The one surprise is seed 21's
forced-lift regression clearing Wilson separation, which shows the cost is
not confined to seed 25.

**Limits.**
- One checkpoint per arm per seed: fresh episodes, not fresh training runs.
- "Uneven" and "forced lift" are the single registered 2.5 cm heightfield
  and dose-0.4 probe.
- The old-episode counts were known when the rules were set. That was
  disclosed, and the fresh episodes reached the same verdict.

**Next (pre-register first).** A cadence continuation that keeps terrain
and lift-off robustness, for example v16's clock with uneven terrain and
forced-lift-style perturbations in the training mix. It must be judged on
these same three retention checks, on fresh episode seeds. Until then, v14
stays adopted, and v16 is kept as the reference push specialist.

Records: `docs/experiments/v16_adoption_2026-11-30/` (`scores.json`, per-seed
`eval_seed_*.json.gz` and `gait_seed_*.json.gz`, logs, `README.md`).

## 2026-12-01 — v17 Terrain-Robust Cadence Continuation From v16 (pre-registration)

**Question.** Can v16's cadence push gain be kept while restoring the
uneven-terrain and forced-lift robustness it lost?

The adoption test (previous entry) did not adopt v16 because of two
failures:
- Uneven retention failed on seed 25 (91 → 192 of 200).
- Forced-lift retention failed pooled (+15.6 points [+12.2, +18.9]) and in
  seeds 21 and 25.

The registered next step was a cadence continuation that keeps terrain
robustness. v16 trained only on push_180, which is pushes on flat ground, so
it never saw a surface that moves the foot's touchdown away from the clock's
schedule.

**Hypothesis (H-terrain-cadence).** Continuing v16 with uneven terrain in half
the training episodes gives a policy that keeps the cadence and the push gain
and passes all three adoption retention checks against frozen v14.

The mechanism, stated so it can be wrong: uneven ground makes the swing foot
land early or late relative to the clock. Learning to absorb that is the same
skill as absorbing a forced swing-leg lift. If the two skills are separate,
uneven passes and forced lift still fails.

**Intervention.**
[`walker_reward_v17_terrain_cadence_continuation`](../src/rl_framework/configs/experiments/walker_reward_v17_terrain_cadence_continuation.yaml)
is the v16 config with two changes:
- the experiment name;
- the training terrain. It becomes a `terrain.mix` that draws one terrain per
  episode, with equal weights, from:
  - v16's push_180 terrain, unchanged;
  - the 2.5 cm uneven heightfield, which is exactly the adoption test's uneven
    condition.

Everything else stays at v16's settings:
- the 0.31 s clock and the 4.5 Hz touchdown cap;
- all reward weights;
- physics, the 37-dim observation and termination;
- PPO hyperparameters;
- the checkpoint's normalizer.

The resume provenance check in the smoke test confirms that terrain is the
only key that differs from the v16 checkpoints' config.

**Forced lift is not trained on.** It stays a held-out probe. The environment
has no training-time swing perturbation, and the probe is an action offset
injected by the evaluator. If forced lift fails while uneven passes, the
following arm adds a swing perturbation to training. That arm needs new
environment code and its own pre-registration.

**Why continue from v16 rather than v14.** The cadence took v16's whole 5M
budget to stabilise from v14 (2026-11-29 disclosure: v14 under the fast clock
fell in 3 of 5 episodes). Starting from v16 keeps the cadence and spends the
budget on terrain. It also tests whether seed 25's collapsed checkpoint can be
repaired, not just avoided.

**Training.**
- 5M steps, seeds 21–25, 24 envs, seeds run sequentially. About 2¼ hours,
  going by the control run.
- Each seed starts from its own v16 `final_model.zip`. The hash prefixes are:
  - 21: `3850c8828f18bad2`
  - 22: `d187257b7fcc4529`
  - 23: `c7a05dbc844b8325`
  - 24: `8b0329a1f2ad6007`
  - 25: `eb7282bdd2eb8e56`
  These are backed up read-only under
  `~/checkpoint_backups/MLenvironment/walker_reward_v16_cadence_continuation/`.
- Launch command:

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUNBUFFERED=1 python -m rl_framework.cli.main multi-seed --config-name walker_reward_v17_terrain_cadence_continuation --seeds 21,22,23,24,25 --max-workers 1 --resume outputs/walker_reward_v16_cadence_continuation/seed_{seed}/checkpoints/final_model.zip
```

**Disclosure: a smoke test before registering.** This is not a result.
- 40 resets of the v17 env drew 16 push and 24 uneven episodes.
- A 1,024-step resumed training run from v16 seed 21 completed (rc 0). It
  continued v16's step count, about 20M, and wrote its outputs to the
  scratchpad, not to `outputs/`.
- No v17 policy was evaluated.

**Evaluation.** The evaluator and scorer are frozen in the commit that
registers this entry:
- `v17` is added to `scripts/walker_v14_evaluation.py`, and with it to
  `walker_gait_speed.py`, which shares its config table;
- the new scorer is `scripts/walker_v17_score.py`.

Run details:
- Frozen v14, v16 and v17 are evaluated together with
  `--policies v14,v16,v17 --episodes 200`.
- Episode seeds are fresh: `3_000_000 + 1000·s` through
  `3_000_000 + 1000·s + 199` for training seed s. These are disjoint from:
  - training, best-model evaluation and every earlier registered evaluation;
  - the adoption test's 2,000,000 block.
- The evaluation conditions are the same as the adoption test's.
- Outputs go to `docs/experiments/v17_terrain_cadence_<date>/`.
- The scorer refuses to score unless:
  - the episode seeds and counts match;
  - v14 and v16 match their registered hashes;
  - the two recorders used the same files and agree on every flat and
    push_180 fall.
- v17's hashes are recorded in the result entry.

**Decision rules.** All pooled statistics are paired, in points, over 1,000
episodes (5 seeds × 200), with a 95% bootstrap interval of 2,000 draws
(rng 0) resampling episodes within seed. These are the adoption test's rules
with v17 in v16's place.

0. **Gate: cadence kept.** v17's mean flat cadence must be at least **5.5 Hz**
   in at least 4/5 seeds.
   - The gate decides only whether the result can be read as a *cadence*
     continuation.
   - It does not change the adoption verdict. If the gate fails and v17 is
     adopted, it is adopted as a terrain continuation, and the cadence push
     mechanism is not claimed for it.
1. **Primary: push_180, v17 − v14.**
   - **Holds** when the interval lies entirely below −5 points and v17 falls
     less than v14 in at least 4/5 seeds.
   - **Refuted** when the interval lies entirely above −5.
   - Otherwise **inconclusive**.
2. **Retention against frozen v14.** All three checks must pass.
   - a. **Flat.** In at least 4/5 seeds, falls are no more than +10 points
     over v14's. In at least 4/5 seeds, displacement is at least 90% of
     v14's.
   - b. **Uneven.** The pooled interval's upper end is at most +5 points, and
     no seed has v17's Wilson fall interval entirely above v14's.
   - c. **Forced lift, dose 0.4.** The same two conditions as uneven.
3. **Adopt v17** only if the primary holds and all three retention checks
   pass. Otherwise v14 stays adopted.
4. **Secondary: push gain kept, v17 − v16 on push_180.** Kept when the pooled
   interval's upper end is at most +5 points. This informs the reading and
   the next step. It does not change adoption.

**What follows.**
- **Adopted:** v17 replaces v14. Record it in STATUS. The forced-lift
  mechanism (uneven training transferring to swing perturbations) is then
  supported but not isolated, because uneven was the only change.
- **Not adopted, forced lift the only failure:** the next candidate adds a
  training-time swing-leg perturbation. That needs new environment code and
  is pre-registered first.
- **Not adopted, uneven fails:** half the budget on uneven was not enough, or
  the clock's short swing cannot cope with uneven ground. Seed 25 decides
  which reading is more likely, and the next arm is chosen from that. Do not
  extend the budget without a pre-registration.
- **Push gain not kept (secondary fails):** halving push training cost
  push robustness. Mixing competes again, as v12 suggested (with caveats,
  2026-11-18). The cadence result itself stands; it was credited
  separately.
- **Primary fails:** report it. v14 stays adopted.

**Prior, stated before training.**
- **Gate:** I expect it to pass. The phase clock still pays for the 0.31 s
  schedule on both terrains.
- **Primary:** I expect it to hold. v16's gain over v14 was −21.4 points
  [−24.6, −18.4], so v17 can lose a third of it and still clear −5.
- **Flat:** I expect it to pass. v16 passed with room to spare.
- **Uneven:** I expect it to pass in most seeds, since it is now
  in-distribution. Seed 25 is the risk: starting from a checkpoint that falls
  in 96% of uneven episodes may not recover in 2.5M uneven steps.
- **Forced lift:** I expect this to be the deciding check, and more likely to
  fail than pass. The forced-lift deficit is specific to the short swing,
  and v17's swing is the same length.
- **Overall:** adoption at roughly 25–30%. Push gain kept at roughly 70%.

**Power.** The adoption test's interval half-widths are 3.1 points on
push_180, 3.8 on uneven and 3.6 on forced lift. v17 should be similar.
- A pooled forced-lift change below about +1 point passes non-inferiority.
- A seed passes the clear-regression check unless the two Wilson intervals
  separate: about a 14–17 point gap at 200 episodes and these rates.

**Limits.**
- Uneven at 2.5 cm is both a training terrain and a retention probe, so the
  uneven check is in-distribution. Forced lift, push_strong, push_timing and
  obstacles are the held-out probes.
- One training run per seed. The attribution control showed that run-to-run
  variance is large (its seed 23).
- There is no "v16 continued 5M on push_180 only" control. If v17 differs
  from v16, the extra 5M steps and the terrain are not separated.
- The forced-lift probe is a single dose and pulse length.

Training has not started.

## 2026-12-01 — v17 Terrain-Robust Cadence Continuation From v16: Result (not adopted; v14 retained)

**Verdict: not adopted. v14 stays adopted.** Forced lift is the only failing
check, which is the registered branch "not adopted, forced lift the only
failure". Uneven retention, which sank v16, now passes by a wide margin,
including seed 25.

**Run.** Pre-registered in the previous entry (79d8387). Training finished
2026-12-01 15:54Z with exit 0 (b239d67). The evaluation ran from commit
b239d67, 16:15–17:19Z, exit 0, with `--policies v14,v16,v17 --episodes 200`
and episode seeds `3_000_000 + 1000·s` onwards. Records and scores are in
[`docs/experiments/v17_terrain_cadence_2026-12-01/`](experiments/v17_terrain_cadence_2026-12-01/).
The scorer's provenance check passed: episode seeds and counts match, v14 and
v16 match their registered hashes, and the two recorders agree. v17
`final_model.zip` hash prefixes:
- 21: `3610f72d27a19b40`
- 22: `7272ae54c889c996`
- 23: `fe778282302b012e`
- 24: `613c218a582cbdb5`
- 25: `b4e1e3bb819bba16`

**Registered rules.** All paired, pooled over 1,000 episodes, 95% bootstrap.

| Rule | Result | Outcome |
|---|---|---|
| 0. Gate: flat cadence ≥ 5.5 Hz in ≥ 4/5 seeds | 6.37–6.43 Hz in 5/5 (v14 3.9–4.2, v16 6.3–6.4) | **passes** |
| 1. Primary: push_180, v17 − v14 | −23.0 points [−26.3, −19.7]; v17 lower in 5/5 | **holds** |
| 2a. Flat retention | falls within +10 points in 5/5; displacement ≥ 90% in 5/5 | **passes** |
| 2b. Uneven retention | pooled −40.3 [−43.7, −37.0]; no seed clearly regressed | **passes** |
| 2c. Forced-lift retention (dose 0.4) | pooled +20.1 [+16.4, +23.8]; seeds 21, 22, 25 clearly regressed | **fails** |
| 3. Adopt v17 | primary holds, 2c fails | **not adopted** |
| 4. Secondary: push_180, v17 − v16 | +1.7 [−0.4, +3.8] (upper ≤ +5) | **push gain kept** |

**Falls per 200 episodes, v14 / v16 / v17.**

| Seed | push_180 | flat | uneven | forced lift 0.4 |
|---|---|---|---|---|
| 21 | 64 / 6 / 10 | 24 / 3 / 4 | 144 / 29 / 21 | 35 / 91 / 111 |
| 22 | 62 / 15 / 19 | 9 / 3 / 2 | 42 / 53 / 4 | 31 / 26 / 61 |
| 23 | 67 / 16 / 24 | 12 / 5 / 3 | 58 / 39 / 9 | 45 / 29 / 54 |
| 24 | 48 / 17 / 13 | 19 / 7 / 8 | 130 / 96 / 22 | 76 / 76 / 47 |
| 25 | 60 / 0 / 5 | 14 / 0 / 2 | 94 / 190 / 9 | 61 / 193 / 176 |

**Reported, not registered** (pooled falls out of 1,000, v14 / v16 / v17):
- push_strong 715 / 245 / 349 and push_timing 359 / 93 / 133. v17 keeps most
  of v16's gain on held-out pushes, but gives back about 10 and 4 points of
  it. Halving push training costs something at forces above the training
  force, even though push_180 itself is kept.
- obstacles_2cm 911 / 741 / 740; obstacles_3cm 991 / 989 / 962. Obstacles
  are unchanged; 10 cm stays at 1,000 falls for all three.
- forced lift, v17 − v16: +3.4 [−0.1, +7.0]. Uneven training did not help
  forced lift at all, and may have made it slightly worse.

**Against the prior.** Gate, primary, flat and secondary went as expected.
Uneven passed better than expected: seed 25 recovered completely (190 → 9),
so a collapsed checkpoint can be repaired by in-distribution training. Forced
lift failed, as I expected was more likely.

**The mechanism was wrong.** The entry stated the mechanism so it could be
wrong: uneven ground and a forced swing lift would be the same skill. They
are not. Uneven falls dropped 34 points relative to v16 while forced-lift
falls did not move (+3.4). Learning to absorb an early or late touchdown on
rough ground does not transfer to an injected swing-leg perturbation. Seed 25
shows it most clearly: uneven 190 → 9, forced lift 193 → 176.

**What this supports.**
- The cadence push gain survives terrain mixing (secondary kept, gate
  passed), which strengthens the earlier credit to cadence.
- The uneven failure was a training-distribution gap, not a limit of the
  short swing.
- The forced-lift deficit is a separate, specific weakness of the cadence
  policies. It is not repaired by uneven ground, and v14 at its slower
  cadence remains better at it in four of five seeds.

**Limits.** Same as registered: one training run per seed; no
push-only 5M v16 continuation to separate the extra steps from the terrain;
uneven is in-distribution; forced lift is a single dose and pulse length.

**Next (as registered).** The next candidate adds a training-time swing-leg
perturbation. It needs new environment code and its own pre-registration
before any training. v14 stays adopted; v17 replaces v16 as the reference
cadence policy, since it matches v16 on push_180 and is far better on uneven.

## 2026-12-02 — v18 Swing-Perturbation Continuation From v17 (pre-registration)

**Question.** Does training under forced swing-leg lifts repair the
forced-lift regression that the short-clock cadence policies carry, while
keeping their push gain and terrain robustness?

v17 (previous entry) failed only forced lift: +20.1 points [+16.4, +23.8]
against v14, with seeds 21, 22 and 25 clearly regressed, and no better than
v16 (+3.4 [−0.1, +7.0]). Uneven training did not transfer to swing
perturbations. The registered next arm was a training-time swing-leg
perturbation, which needed new environment code.

**Hypothesis (H-swing-train).** Continuing v17 with forced-lift pulses on a
quarter of raw lift-offs gives a policy that keeps the cadence and the push
gain, keeps uneven and flat retention, and passes forced-lift retention
against frozen v14.

The mechanism, stated so it can be wrong: the forced-lift deficit is a skill
the policy never practised, not a limit of the 0.31 s swing. If the short
swing physically leaves too little room to recover, training under the pulse
will not close the gap, and forced lift still fails.

**New environment code.** `environment.swing_perturbation` (default off) adds
the evaluator's forced-lift probe to training:
- On a leg's raw contact-to-air transition, a pulse is drawn with
  `probability`, and its dose uniformly from `dose_range`.
- For the leg's first `pulse_steps` airborne steps, `dose × (−0.6, +1.0)` is
  added to that leg's (hip, knee) action, then the action is clipped again.
  This happens before action latency, as in the probe.
- Contacts are the previous step's, both down at reset, exactly as in
  `scripts/walker_forced_lift.py`. A test checks that an env with
  probability 1 and dose 0.4 reproduces a hand-applied probe rollout
  bit-for-bit, and that a disabled section leaves rollouts unchanged.
- Draws come from a dedicated RNG (`[seed, 0x5717]`), so terrain, push and
  noise streams are unchanged.
- `info["swing_pulse"]` reports whether a pulse acted on the step.
- **Every evaluation env drops the section** (`TaskSpec.evaluation_env_config`):
  CLI `eval`, best-model evaluation during training, `walker_diagnostics`,
  `walker_v14_evaluation.py` and `walker_gait_speed.py`. The evaluator's
  probe therefore never stacks on a training pulse, and v18's other
  conditions are scored unperturbed, like v14's and v17's.

**Intervention.**
[`walker_reward_v18_swing_perturbation_continuation`](../src/rl_framework/configs/experiments/walker_reward_v18_swing_perturbation_continuation.yaml)
is the v17 config with two changes:
- the experiment name;
- `environment.swing_perturbation`: `probability 0.25`, `dose_range [0.2, 0.6]`,
  `pulse_steps 8`, on all training terrains.

Everything else stays at v17's settings: the 50/50 push_180/uneven mix, the
0.31 s clock and 4.5 Hz touchdown cap, all reward weights, physics,
observation, termination, PPO hyperparameters and the checkpoint's
normalizer. The resume provenance check in the smoke test confirms that
`swing_perturbation` is the only key that differs from the v17 checkpoints'
config.

**Why these values.** The range brackets the registered probe dose (0.4) so
the policy cannot learn one exact offset. A quarter of lift-offs keeps most
steps unperturbed, so flat and push gaits still get most of the training.
The pulse length is the probe's.

**Forced lift is now in-distribution.** The dose-0.4, 8-step probe is inside
the training range. Passing forced-lift retention would show the skill was
trainable, not that it generalises. push_strong, push_timing and obstacles
stay held out.

**Training.**
- 5M steps, seeds 21–25, 24 envs, seeds run sequentially. About 2¼ hours,
  going by v17.
- Each seed starts from its own v17 `final_model.zip`. The hash prefixes are:
  - 21: `3610f72d27a19b40`
  - 22: `7272ae54c889c996`
  - 23: `fe778282302b012e`
  - 24: `613c218a582cbdb5`
  - 25: `b4e1e3bb819bba16`
  These match the result entry and are backed up under
  `~/checkpoint_backups/MLenvironment/walker_reward_v17_terrain_cadence_continuation/`.
- Launch command:

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUNBUFFERED=1 python -m rl_framework.cli.main multi-seed --config-name walker_reward_v18_swing_perturbation_continuation --seeds 21,22,23,24,25 --max-workers 1 --resume outputs/walker_reward_v17_terrain_cadence_continuation/seed_{seed}/checkpoints/final_model.zip
```

**Disclosure: a smoke test before registering.** This is not a result.
- Ten stochastic episodes of frozen v17 seed 21 in the v18 training env
  (episode seeds 500–509): 143 raw lift-offs per episode on average (raw
  contact chatter counts, as in the probe), about 36 pulses, and a pulse
  acting on 25% of steps. One episode fell. No other outcome was looked at.
- A 1,024-step resumed training run from v17 seed 21 completed (rc 0). It
  continued v17's step count, about 25M, and wrote its outputs to the
  scratchpad, not to `outputs/`.
- No v18 policy was evaluated.

The pulse rate is higher than the ~21 per episode I estimated from cadence,
because raw contact transitions include chatter. I kept probability 0.25
rather than tune it on this number: the probe counts lift-offs the same way,
so the training and probe distributions match.

**Evaluation.** The evaluator and scorer are frozen in the commit that
registers this entry:
- `v18` is added to `scripts/walker_v14_evaluation.py`, and with it to
  `walker_gait_speed.py`, which shares its config table;
- the new scorer is `scripts/walker_v18_score.py`.

Run details:
- Frozen v14, v17 and v18 are evaluated together with
  `--policies v14,v17,v18 --episodes 200`.
- Episode seeds are fresh: `4_000_000 + 1000·s` through
  `4_000_000 + 1000·s + 199` for training seed s. They are disjoint from
  training, best-model evaluation and every earlier registered evaluation
  (including the 2,000,000 and 3,000,000 blocks).
- The evaluation conditions are the same as the v17 test's.
- Outputs go to `docs/experiments/v18_swing_perturbation_<date>/`.
- The scorer refuses to score unless the episode seeds and counts match, v14
  and v17 match their registered hashes, and the two recorders used the same
  files and agree on every flat and push_180 fall. v18's hashes are recorded
  in the result entry.

**Decision rules.** These are v17's rules with v18 as the candidate and v17
as the reference. All pooled statistics are paired, in points, over 1,000
episodes (5 seeds × 200), with a 95% bootstrap interval of 2,000 draws
(rng 0) resampling episodes within seed.

0. **Gate: cadence kept.** v18's mean flat cadence must be at least **5.5 Hz**
   in at least 4/5 seeds. As before, it decides only whether the result can
   be read as a cadence continuation, not adoption.
1. **Primary: push_180, v18 − v14.** **Holds** when the interval lies
   entirely below −5 points and v18 falls less than v14 in at least 4/5
   seeds. **Refuted** when it lies entirely above −5. Otherwise
   **inconclusive**.
2. **Retention against frozen v14.** All three checks must pass.
   - a. **Flat.** In at least 4/5 seeds, falls are no more than +10 points
     over v14's, and displacement is at least 90% of v14's.
   - b. **Uneven.** The pooled interval's upper end is at most +5 points, and
     no seed has v18's Wilson fall interval entirely above v14's.
   - c. **Forced lift, dose 0.4.** The same two conditions as uneven.
3. **Adopt v18** only if the primary holds and all three retention checks
   pass. Otherwise v14 stays adopted.
4. **Secondary, against v17.** These inform the reading and the next step;
   they do not change adoption.
   - a. **Push gain kept:** v18 − v17 on push_180 has upper end at most
     +5 points.
   - b. **Uneven gain kept:** v18 − v17 on uneven has upper end at most
     +5 points.
   - c. **Lift trained:** v18 − v17 on forced lift has upper end below 0.

**What follows.**
- **Adopted:** v18 replaces v14 as the adopted walker. Record in STATUS that
  its forced-lift robustness is in-distribution, and that a held-out swing
  perturbation (another dose or pulse length) is the next probe.
- **Not adopted, forced lift fails but 4c holds:** training helps but not
  enough. A larger budget or probability is a new arm, pre-registered first.
- **Not adopted, forced lift fails and 4c fails:** the pulse was not learned
  at this budget, which supports the short-swing limit reading. The next
  candidate would change the clock, not the training mix.
- **Push or uneven gain lost (4a or 4b fails):** the perturbation competes
  with the other skills. Report it; it bears on any later mix.
- **Primary fails:** report it. v14 stays adopted.

**Prior, stated before training.**
- **Gate:** I expect it to pass. Pulses shorten some swings but the clock
  still pays for its schedule.
- **Primary:** I expect it to hold. v17's gain is −23.0 points, so v18 can
  lose most of it and still clear −5.
- **Flat and uneven:** I expect both to pass, with flat displacement the
  closer of the two if the policy learns a more cautious swing.
- **Forced lift:** in-distribution now, so I expect a clear improvement over
  v17 (4c holds, about 70%). Passing retention against v14 needs v18 to
  remove the whole +20-point gap; I put that at about 40%.
- **Overall:** adoption at roughly 35%.

**Power.** v17's interval half-widths were 3.3 points on push_180, 3.4 on
uneven and 3.7 on forced lift; v18 should be similar. A pooled forced-lift
change below about +1 point passes non-inferiority, and a seed fails the
clear-regression check only if its Wilson interval separates from v14's
(about a 14–17 point gap at 200 episodes).

**Limits.**
- Forced lift at dose 0.4 is in-distribution; uneven at 2.5 cm still is too.
  The held-out probes are push_strong, push_timing and obstacles.
- One training run per seed.
- There is no "v17 continued 5M without the perturbation" control. If v18
  differs from v17, the extra 5M steps and the perturbation are not
  separated. v16 → v17's push_180 change (+1.7) suggests extra steps alone
  move push little, but that was a different change.
- The forced-lift probe is a single dose and pulse length.

Training has not started.

## 2026-12-05 — v18 Swing-Perturbation Continuation From v17: Result (adopted; replaces v14)

**Verdict: adopted. v18 replaces v14 as the adopted walker.** Every registered
rule passes: the gate, the primary, all three retention checks, and all three
secondaries. This is the registered branch "adopted", with the caveat it
names: v18's forced-lift robustness is in-distribution.

**Run.** Pre-registered in the previous v18 entry (915c9b8). Training ran
2026-12-05 02:56–04:39Z with exit 0 (981ca63); the resume provenance check
found `swing_perturbation` the only differing key in all five seeds. The
evaluation ran from commit 981ca63, 04:57–05:57Z, exit 0, with
`--policies v14,v17,v18 --episodes 200` and episode seeds
`4_000_000 + 1000·s` onwards. Records and scores are in
[`docs/experiments/v18_swing_perturbation_2026-12-04/`](experiments/v18_swing_perturbation_2026-12-04/).
The scorer's provenance check passed: episode seeds and counts match, v14 and
v17 match their registered hashes, and the two recorders agree. v18
`final_model.zip` hash prefixes:
- 21: `89a96c67c4d44c6c`
- 22: `f8a44ae7b8e749d9`
- 23: `e35880d939ae35e5`
- 24: `ba9e4c8c821ccbb8`
- 25: `84c5b0b0b2091dd5`

They are backed up read-only under
`~/checkpoint_backups/MLenvironment/walker_reward_v18_swing_perturbation_continuation/`.

**Registered rules** (paired, points, 1,000 episodes, 95% bootstrap):
0. **Gate: passes.** Flat cadence 6.34–6.44 Hz in 5/5 seeds (v14 3.87–4.18).
1. **Primary: holds.** push_180 v18 − v14 = **−22.3 [−25.4, −19.2]**, v18
   lower in 5/5 seeds (falls per seed, v14 → v18: 78→31, 59→15, 55→12,
   56→9, 47→5).
2. **Retention against v14: all pass.**
   - a. Flat: falls within +10 points in 5/5 seeds and displacement ≥ 90% of
     v14's in 5/5. Pooled, v18 falls 6.0 points less than v14 [−7.9, −4.3].
     The closest displacement is seed 25: 13.64 m against v14's 13.67 m.
   - b. Uneven: **−40.0 [−43.3, −36.7]**, no seed clearly regressed.
   - c. Forced lift, dose 0.4: **−18.5 [−21.7, −15.3]**, no seed clearly
     regressed. Falls per seed, v14 / v17 / v18: 42/118/16, 35/68/32,
     50/58/11, 83/67/16, 68/170/18.
3. **Adopt: yes.**
4. **Secondaries against v17: all hold.**
   - a. Push gain kept: −1.7 [−4.0, +0.7].
   - b. Uneven gain kept: +0.6 [−1.7, +2.8].
   - c. Lift trained: **−38.8 [−42.1, −35.4]**. v17's forced-lift deficit is
     gone, pooled and in every seed, including seed 25 (170 → 18).

**Reported, not scored.**
- **Held-out pushes improve further over v17.** Falls out of 1,000,
  v14 / v17 / v18: push_strong 663 / 367 / 316, push_timing 361 / 128 / 92.
  v18 is lower than v14 in 5/5 seeds on both (Wilson-separated); against
  v17 only seed 25's push_strong separates (44 → 20).
- **Obstacles stay hard.** At 2 cm, falls are 885 / 737 / 670 of 1,000;
  v18 is clearly worse than v17 in seed 24 (167 → 192) and clearly better in
  seed 23 (157 → 78). At 3 cm and 10 cm all three policies fail almost every
  episode.
- **Forced lift at dose 0.0** (the probe without the pulse) is 81 / 20 / 19:
  v18's dose-0.4 gain is specific to the pulse, not to general stability.
- **Gait.** Step length 0.165–0.180 m (v17 0.170–0.188, v14 0.241–0.276).
  Flat displacement 13.64–14.65 m and return 1358–1542, close to v17's
  (13.77–15.24 m, 1381–1585) and above v14's in 5/5 for return.
- **Per-seed against v17 on push_180,** seed 21 rose 17 → 31 without Wilson
  separation; the other four fell or held.

**Reading.**
- H-swing-train holds. The forced-lift deficit of the short-clock policies
  was a skill they had not practised, not a limit of the 0.31 s swing: 5M
  steps with pulses on a quarter of lift-offs removed it entirely, and v18
  is now better than v14 on forced lift as well as on every push and terrain
  condition scored.
- Nothing measured was paid for it. Push, uneven and flat moved by less than
  2 points against v17, and the held-out pushes improved.
- The prior underestimated this. I put forced-lift retention at about 40%
  and adoption at about 35%; both passed with wide margins.

**Limits.**
- Forced lift at dose 0.4 and 8 steps is inside the training distribution.
  The forced-lift result shows trainability, not generalisation to other
  swing perturbations.
- One training run per seed; fresh episodes, not fresh training runs.
- There is no "v17 continued 5M without the perturbation" control. Since v18
  matches v17 on everything except forced lift, extra steps alone are an
  unlikely explanation of the forced-lift change, but that is not tested.
- 3 cm and 10 cm obstacles remain unsolved by every policy.

**Next.**
- v18 is the adopted walker; record it in STATUS.
- The registered follow-up probe is a **held-out swing perturbation**: other
  doses (for example 0.8) and pulse lengths, and a pulse on the stance leg or
  at mid-swing, against v14 and v17. Pre-register it before running.

## 2026-12-05 — Held-Out Swing-Perturbation Probe of v18 (pre-registration)

**Question.** Does v18's forced-lift robustness generalise to swing
perturbations it was never trained on, or did training teach it the one
pulse it saw?

v18 (previous entry) was adopted with forced lift −38.8 points
[−42.1, −35.4] against v17. That probe (dose 0.4, 8 steps from lift-off,
hip −0.6 / knee +1.0 on the lifting leg) is inside v18's training
distribution (dose 0.2–0.6, same pulse), so the result shows trainability,
not generalisation.

**Hypothesis (H-swing-general).** Against v17, the same policy before
perturbation training, v18 falls less under held-out swing perturbations.

The mechanism, stated so it can be wrong: perturbation training taught a
general swing-recovery skill (re-placing the foot, catching the torso), not
a reflex to one offset. If it taught the reflex, v18 is no better than v17
off the trained pulse, and on the reversed pulse it may be worse.

**Probe** (`scripts/walker_swing_probe.py`, new). On flat ground, with the
policy sampling stochastically and in the loop, it adds an action offset in
these seven conditions:

| Probe | Offset | In training? |
|---|---|---|
| `none` | none (paired baseline) | — |
| `trained` | dose 0.4, 8 steps from lift-off, lifting leg | yes (validity check) |
| `dose_0.7` | dose 0.7, otherwise as trained | no: above the 0.2–0.6 range |
| `late` | dose 0.4, starting 4 steps after lift-off | no: mid-swing timing |
| `reverse` | dose 0.2, direction hip +0.6 / knee −1.0 (foot driven down) | no: direction |
| `stance` | dose 0.4 on the *other* leg while it is down, first 8 steps of each swing | no: leg |
| `hip_only` | dose 0.4, direction hip −1.0 / knee 0 | no: direction |

- Lift-off bookkeeping is the env's `SwingPerturber`'s, on raw contacts. A
  unit test checks that `trained` gives the same offsets as the training
  perturbation, step for step. On checkpoints, `trained` reproduces
  `walker_forced_lift.run_dose` exactly.
- **A cold-start quirk found while building it.** The first episode a freshly
  built evaluation env runs differs from a later replay of the same seed
  (`run_dose` shows this too; one `reset()` does not fix it). The probe runs
  and discards a warm-up episode on seed `first − 1`, so all seven probes are
  paired episode for episode. Earlier registered forced-lift numbers carry
  this quirk on their first dose-0 episode only (1 of 200 per seed).
- **Calibration, disclosed.** Doses were chosen on v14 and v17 only, 12
  episodes × seeds 21, 23 and 25, on episode block 910000+ (disjoint from
  the registered block).
  - v17 falls in 30–36 of 36 episodes at every dose of 0.5 or more, so
    `dose_0.7` saturates v17. There the contrast asks only whether v18
    survives at all.
  - Reverse 0.2 puts v17 at about 40%.
  - In a 6-episode smoke run before calibration (block 900000+, seed 21),
    v18 fell in 6/6 at dose 0.8 and in 6/6 at reverse 0.4. Those two
    numbers were seen before the rules below were fixed.

**Run.** `PYTHONPATH=scripts python scripts/walker_swing_probe.py --seed s
--policies v14,v17,v18 --episodes 200 --episode-seed-base 5000000+1000·s`
for s = 21–25, five processes in parallel with `OMP_NUM_THREADS=1`
(about 40 min), records gzipped to
`docs/experiments/v18_swing_probe_2026-12-05/probe_seed_<s>.json.gz`.
Scored by `scripts/walker_swing_probe_score.py`. It refuses to score unless
the episode seeds, counts, probe definitions and all three checkpoints match:
- v14 as registered 2026-11-29;
- v17 from its 2026-12-01 result;
- v18 from its 2026-12-05 result: 21 `89a96c67c4d44c6c`, 22
  `f8a44ae7b8e749d9`, 23 `e35880d939ae35e5`, 24 `ba9e4c8c821ccbb8`, 25
  `84c5b0b0b2091dd5`.

**Rules.** Fall rate in points, paired by episode, pooled over 5 seeds ×
200 episodes, with a 95% bootstrap interval (2000 draws, rng 0) resampling
episodes within seed (within seed × probe when pooling probes).
0. **Validity.** On `trained`, the v18 − v17 interval lies entirely below 0.
   If it does not, the probe is not measuring what v18 learned and the
   result is void.
1. **Primary (H-swing-general).** v18 − v17 pooled over the five held-out
   probes.
   - Holds when the interval lies entirely below −5 points and v18 falls
     less than v17 (summed over the held-out probes) in at least 4/5 seeds.
   - Refuted when the interval lies entirely above −5 points.
   - Otherwise inconclusive.
2. **Per probe** (informs the reading). v18 generalises to a probe when its
   v18 − v17 interval lies entirely below 0.
3. **Weakness flag.** A held-out probe on which the v18 − v14 interval lies
   entirely above +5 points is recorded in STATUS as a known weakness of the
   adopted walker. This probe does not by itself revisit v18's adoption: no
   policy was selected on these perturbations.

Reported, not scored: v18 − v14 and v17 − v14 per probe, the pooled
held-out v18 − v14, per-seed counts with Wilson separation, and the pulse
steps and return per probe.

**Decisions.**
- Holds: swing-perturbation training generalises. The next walker arm
  targets obstacles, the remaining unsolved condition (3 cm and 10 cm fail
  for every policy).
- Refuted, or holds on fewer than three probes: the training taught the
  trained pulse. The next arm broadens the training distribution (random
  timing, direction and leg) before moving on.
- Inconclusive: report it. More episodes alone do not justify a rerun.

**Prior.**
- Validity holds: about 95% (it replicates a −38.8-point result).
- Primary holds: about 45%.
- Per probe, v18 generalises:
  - `late`: about 65%;
  - `hip_only`: about 55%;
  - `dose_0.7`: about 25% (v18 fell 6/6 at 0.8 in the smoke run);
  - `reverse`: about 25% (6/6 at reverse 0.4);
  - `stance`: about 35%.
- At least one weakness flag against v14: about 40%. v14 falls far less
  than v17 at high doses, so `dose_0.7` is the likeliest.

## 2026-12-05 — Held-Out Swing-Perturbation Probe of v18: Result (holds; one weakness flag)

Run from commit eb8aef7 as registered (previous entry): 5 seeds × 200
episodes from block 5,000,000 + 1000·s, 7 probes, v14/v17/v18. Provenance
checks passed. Evidence: `docs/experiments/v18_swing_probe_2026-12-05/`.
An earlier identical run from the same commit (output to the gitignored
`outputs/_reports/`) produced byte-identical records, so this is a
deterministic replication, not a second draw.

**Outcome by rule** (fall rate in points, paired, 95% bootstrap):
0. Validity: `trained` v18 − v17 −34.5 [−37.6, −31.3]. **Valid.**
1. Primary: held-out v18 − v17 −17.1 [−18.5, −15.6]; v18 has fewer held-out
   falls in 5/5 seeds. **H-swing-general holds.**
2. Per probe, v18 − v17: `dose_0.7` −27.8 [−30.8, −24.7], `late` −11.5
   [−14.0, −8.9], `reverse` −5.8 [−9.4, −2.2], `stance` −7.3 [−10.1, −4.3],
   `hip_only` −33.0 [−36.7, −29.3]. **Generalises to all five.**
3. Weakness flag: `reverse` v18 − v14 +8.8 [+5.4, +12.3]. **One flag.**

Pooled falls of 1,000, v14/v17/v18: `none` 62/28/18, `trained` 247/437/92,
`dose_0.7` 707/903/625, `late` 95/162/47, `reverse` 201/347/289, `stance`
104/238/165, `hip_only` 396/729/399.

**Reported, not scored, and it qualifies the headline.** Against v14, v18
has **no net held-out gain**: +0.4 [−1.1, +1.9]. v17 was worse than v14 on
every perturbed probe (+6.7 to +33.3 points). So most of v18's gain over v17
recovers what the cadence lineage (v16 → v17) lost; it does not add swing
robustness beyond v14. v18 beats v14 near the trained pulse (`dose_0.7`
−8.2 [−11.8, −4.5], `late` −4.8 [−7.0, −2.6]), ties on `hip_only` (+0.3),
and is worse on the two probes furthest from training: `reverse` (flagged)
and `stance` (+6.1 [+3.2, +8.9], not flagged). Per seed, held-out v18 − v14
is +9.7, +10.5, −9.0, −18.6, +9.6 for seeds 21–25.

Unregistered sensitivity check: dropping any one seed leaves held-out
v18 − v17 between −14.8 and −19.4 with every interval below −13. Seed 25's
v17 collapses on `stance` (161/200), which inflates that probe's v18 − v17.

**Mechanism.** In part. v18 learned more than a reflex to one offset: it
copes with a higher dose, later timing and a different direction
(`hip_only`). It is weakest when the pulse drives the swing foot down
(`reverse`) or hits the stance leg. This matches the pre-calibration smoke
run (6/6 falls at reverse 0.4).

**Priors against outcome.** Validity (~95%): yes. Primary (~45%): yes. Per
probe, every prior was below 70% and all five generalised, including
`dose_0.7` and `reverse` at ~25%. Weakness flag (~40%): yes, but on
`reverse`, not on `dose_0.7`, where v18 beat v14. The priors were anchored
on v18's smoke falls outside the registered doses, not on how weak v17 is
relative to v14.

**Decision (as registered).** Holds on at least three probes, so the next
walker arm targets **obstacles**. The `reverse` weakness goes into STATUS as
a known weakness of the adopted walker; it does not revisit v18's adoption.
The broader-distribution arm (random timing, direction and leg) was not
triggered. It remains the direct remedy if the `reverse` and `stance`
weaknesses matter later.

**Limits.** Flat terrain, action-space pulses only, stochastic actions. The
registered reference (v17) is weak relative to v14, so beating it is a low
bar. `dose_0.7` saturates v17. Doses were calibrated on v14 and v17, and two
v18 smoke numbers were seen before the rules were fixed (disclosed in the
pre-registration).

## 2026-12-05 — v19 obstacle continuation from v18 (pre-registration)

**Hypothesis.** Adding 2.5 cm obstacle exposure improves held-out 3 cm
passage with recovery in at least four of five seeds. Repeated 3 cm
courses still end in falls in nearly every v18 episode. The earlier paired v14 diagnostic found that
loaded front-face foot contact preceded the fall in 67.7% of adverse 3 cm
replays. It also found post-crossing falls, so passage includes recovery.
That diagnostic used v14. v18's shorter gait may fail differently.

**Intervention.** Use `walker_reward_v19_obstacle_continuation` to
continue the five v18 final checkpoints (seeds 21–25) for 5M steps each.
Add fixed 2.5 cm obstacles at weight 1 to the existing weight-1 180 N push
and 2.5 cm uneven terrains. Each terrain occupies one third of episode
starts in expectation. The production obstacle builder uses randomized
spacing. v18's gait, reward, observation, physics and training-time swing
perturbation are unchanged. Train sequentially by seed with 24 CPU
environments, using the seed-matched v18 normalizer.

```bash
source .venv/bin/activate
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUNBUFFERED=1 python -m rl_framework.cli.main multi-seed \
  --config-name walker_reward_v19_obstacle_continuation --seeds 21,22,23,24,25 --max-workers 1 \
  --resume 'outputs/walker_reward_v18_swing_perturbation_continuation/seed_{seed}/checkpoints/final_model.zip'
```

**Evaluation.** Compare the frozen v18 control with the v19 final
checkpoints. Use 200 stochastic episodes per policy, seed and condition,
with fresh paired episode seeds `6_000_000 + 1000 * seed + index`.
Use the registered v14 first-obstacle geometry and definitions on a single
3 cm box, and the standard randomized-spacing 3 cm transfer course.
Evaluate flat, uneven 2.5 cm, push_180, push_strong, push_timing and forced
lift (dose 0.4, eight steps). Also report the reverse pulse (dose 0.2) as
a known v18 weakness. Evaluation uses frozen observation normalization
and disables the training perturbation. Freeze the evaluator and scorer
before testing either policy on the fresh block.

**Decision rules.**

- **Primary.** A single-box success requires both feet and torso past the
  far edge followed by 60 steps without a fall. Count a win when v19's
  95% Wilson success interval lies entirely above v18's. The hypothesis
  holds at 4–5 wins, is refuted at 0–1, and is otherwise inconclusive.
  Report first-contact type, passage, post-crossing falls, and course distance.
- **Repeated course.** v19's 3 cm fall interval must lie entirely below
  v18's in at least 3/5 seeds.
- **Retention.** For flat, at least 4/5 seeds must have both falls within
  +10 points of v18 and displacement at least 90% of v18. For each push
  condition, uneven, and the dose-0.4 lift probe, the upper end of the
  95% interval for the pooled fall difference must be at most +5 points.
  No seed's
  v19 fall interval may lie entirely above v18's. Use 2,000 bootstrap
  draws, RNG seed 0, resampling paired episodes within seed. Report the
  reverse pulse separately.
- **Adoption.** Adopt only if the primary, repeated-course and all
  retention checks pass. If the primary holds and the repeated-course
  check fails, inspect repeated exposure before revising the policy.

The v15 protocol remains the historical proposal from v14. This arm tests
the obstacle target from the adopted v18 base and keeps its existing
training terrains in the mix. The comparison measures the full continuation,
including the extra updates and changed terrain proportions. The 3 cm
height is held out, and a 10 cm claim is outside this experiment.

A construction smoke test reset and stepped the three training terrains
and checked finite observations and rewards. It evaluated no policy.

## 2026-12-05 — v19 obstacle continuation: evaluator and scorer frozen (addendum)

This addendum leaves the pre-registration above unchanged. It was written
while v19 training was running, before either policy ran on the registered
episode block.

**Frozen at commit 2b88597.** `scripts/walker_v19_evaluation.py` records the
test, and `scripts/walker_v19_score.py` scores it. The evaluation runs once
per seed with default arguments, so 200 episodes for v18 and v19 on episode
seeds `6_000_000 + 1000 * seed + index`:

```bash
source .venv/bin/activate
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH=scripts python scripts/walker_v19_evaluation.py \
  --seed 21 --out docs/experiments/v19_obstacle_continuation_2026-12-05/v19_seed_21.json.gz
PYTHONPATH=scripts python scripts/walker_v19_score.py \
  --dir docs/experiments/v19_obstacle_continuation_2026-12-05 \
  --out docs/experiments/v19_obstacle_continuation_2026-12-05/scores.json
```

What each evaluation part reuses:

- **Transfer conditions and forced lift.** These run through
  `walker_v14_evaluation.evaluate` unchanged.
- **Single box.** This reuses the v14 first-obstacle `replay`: one 3 cm box
  at x 1.10–1.30 m, plus the flat pairing arm.
- **Reverse pulse.** This is the swing probe's `reverse` (dose 0.2), run
  after its warm-up episode.

**Readings fixed before results.** The registration left four points open.
They are settled here and coded into the scorer:

1. **Single-box denominator.** Every episode counts. A fall before the box,
   a stall, or a crossing censored by the time limit inside 60 steps is not
   a success. Censored crossings are counted and reported.
2. **Flat retention.** The fall rule and the displacement rule must both
   hold *in the same seed*, in at least 4/5 seeds.
3. **"No seed clearly worse".** This applies to each pooled retention
   condition: push_180, push_strong, push_timing, uneven and lift 0.4.
   Flat has its own rule.
4. **Pairing.** A 3 cm box replay that does not match its flat arm bitwise
   before first contact is recorded, not aborted. The scorer refuses to
   score if any replay is unmatched.

The scorer also refuses if any of these fail: the episode seeds and counts,
v18's registered checkpoint hashes, and the v19 checkpoint and normalizer,
which are checked against `outputs/` when present.

**Smoke test.** v18 alone ran 2 episodes per condition on the
off-registration block 7,921,000 (seed 21). This shows only that the
pipeline runs, so no rate is reported. One process takes about 16 s per
episode per policy across all conditions, which is roughly 2 h per seed for
both policies. No policy has been evaluated on the registered block.

**Priors, stated before any v19 checkpoint exists:**

| Prediction | Prior |
|---|---|
| Primary holds (4–5 wins) | ~50% |
| Primary refuted (0–1 wins) | ~20% |
| Repeated course passes (≥3/5) | ~50% |
| Flat retention passes | ~85% |
| All five pooled retention conditions pass | ~55%; push_strong is the likeliest failure, because push exposure drops from 1/2 to 1/3 of episodes |
| v19 adopted | ~25% |
| Reverse v19 − v18 interval includes 0 | ~65% |
| v18's single-box success is below v14's registered 39% (194/500) | ~55%, because v18's shorter step may catch the front face more often |

## 2026-12-05 — v19 training complete; correction to the freeze addendum

**Training finished.** All five seeds resumed from the v18 final checkpoints
and reached 35,007,216 steps, one seed at a time. Final checkpoints were
written at 17:26Z (seed 21), 17:43Z, 18:01Z, 18:18Z and 18:36Z (seed 25).
The final checkpoint and normalizer SHA-256s, and the per-seed config hashes,
are in `docs/experiments/v19_obstacle_continuation_2026-12-05/training_complete.txt`.
The evaluator records the hashes it loads, and the scorer checks them against
`outputs/` when present.

In-training evaluation (training-mix terrain, not the registered test; mean
return, fall rate): seed 21 1255, 20%; 22 1285, 20%; 23 1212, 20%; 24 1128,
25%; 25 1026, 40%. The aggregate mean is 1181 (95% CI 1092–1259). These numbers
are not scored and do not bear on any registered rule.

**Correction.** The addendum above says its priors were "stated before any v19
checkpoint exists". That is wrong. The freeze commits (2b88597 and 4a267c9,
both 17:17Z) came after seed 21 had already written its 31M, 32M and 33M
intermediate checkpoints (17:00Z, 17:08Z and 17:16Z). The accurate statement:
the evaluator, scorer, readings and priors were fixed **before any v19 final
checkpoint existed and before any v19 checkpoint was loaded, evaluated or
inspected**. Only file listings and training-log lines (step counts and
in-training returns) had been seen. The earlier entry is left as written; this
entry supersedes that one sentence.

## 2026-12-06 — v19 scoring: pairing deviation registered before scoring

**What happened.** The registered evaluation finished for all five seeds
(records in `docs/experiments/v19_obstacle_continuation_2026-12-05/`). The
frozen scorer (2b88597) refused to score under reading 4 of the freeze
addendum: 2 of the 2,000 single-box replays fail the flat-arm pairing check.

- Seed 21, v18, episode 6021195.
- Seed 22, v19, episode 6022004.

**Cause.** Both reproduce bit for bit on re-run, so this is not
nondeterminism. The 3 cm arm splits from the flat arm 1 step (seed 21) and 5
steps (seed 22) before the first contact manifold that `getContactPoints`
reports. At those steps the nearest robot-box distance is 1.3 mm and 3.1 mm,
inside Bullet's collision margin. The solver acts on the foot before any
contact point is reported. In seed 22 the gap jumps from 3.1 mm back to
6.8 mm with no contact listed, and in both cases the reported manifold lags
one tick behind penetration. The box acted on the robot in both episodes, so
the box outcome is valid. Only the "approach unaffected by the box" marker
fires late.

**Disclosure.** Diagnosing this exposed the outcomes of these two replays and
no others: the seed 21 v18 replay fell before crossing, and the seed 22 v19
replay succeeded. No score, rate or other record was computed or read.

**Deviation, fixed before scoring.** `scripts/walker_v19_score_deviation.py`
wraps the frozen scorer without changing it. It applies three treatments to
exactly these two replays and refuses any other unmatched replay:

| Treatment | Rule | Role |
|---|---|---|
| `observed` | Each replay counts by its observed 3 cm outcome, as if matched. | **Scored treatment** |
| `fail` | Both replays count as non-successes. | Bound |
| `succeed` | Both replays count as successes. | Bound |

The verdict is the primary verdict together with the adoption decision. If it
is the same under all three treatments, it is reported as the result.
Otherwise the result is **unresolved**, and v19 is not adopted. Every other
rule, reading and prior stands as registered.

**Lesson.** The pairing check should test proximity, not reported manifolds:
for example, "no robot-box closest distance under the collision margin before
divergence". A future obstacle evaluator should use that check, or should
register a tolerance for margin contacts.

## 2026-12-06 — v19 obstacle continuation: result

**Primary inconclusive (3/5 seed wins); v19 is not adopted.** Scored with
`scripts/walker_v19_score_deviation.py` under the pairing deviation registered
above. The verdict is identical under the observed, all-fail and all-succeed
treatments. The full tables are in
`docs/experiments/v19_obstacle_continuation_2026-12-05/README.md`.

| Rule | Result |
|---|---|
| Primary (single 3 cm box, success = cross + 60 steps) | wins in seeds 21, 22, 24 → **inconclusive** |
| Repeated 3 cm course | 3/5 → passes |
| Flat retention | 5/5 → passes |
| push_180 / push_strong / push_timing | +5.9 [+3.2, +8.5] / +11.9 [+7.8, +15.8] / +9.2 [+6.2, +12.2] points → **all fail** |
| Uneven 2.5 cm | −2.7 [−4.7, −0.7] → passes |
| Forced lift 0.4 | +13.6 [+10.7, +16.4] → **fails** |

**What held.** Obstacle exposure improves obstacles. Pooled single-box success
rose from 538/1,000 to 723/1,000 (+18.5 [+14.8, +22.5] points), with v19 ahead
in every seed. Front-face entry falls dropped from 262 to 163 and
post-crossing falls from 114 to 58. 2 cm course falls fell by 23.2 points and
3 cm course falls by 10.3 points, and course distance rose 55%. Flat walking
is unchanged in falls and 10–23% further.

**What was refuted.** The hypothesis that 2.5 cm exposure gives clear 3 cm
passage gains in at least four of five seeds: seeds 23 and 25 gained only 8
and 19 successes. So was the assumption that keeping push and uneven terrain
in the mix preserves their robustness. Push falls rose in every push test,
concentrated in seeds 22, 23 and 25, and forced-lift falls rose 13.6 points
even though the swing perturbation was unchanged. Seed 25 also collapsed on
the reverse pulse (40 to 161 falls).

**Also refuted (prior).** v18's single-box success, 53.8%, is well above v14's
registered 39%, not below it.

**Priors.** Of the eight stated priors, the repeated course, flat retention
and the reverse interval including 0 came out as favoured (reverse barely:
upper end 0.0). Primary-holds (~50%), all-pooled-retention (~55%) and
adoption (~25%) did not. The priors expected at most a marginal push_strong
failure, not a broad push and lift regression.

**Decision.** v18 stays adopted. The pre-registration set no follow-up for an
inconclusive primary with failed retention. A next obstacle arm should
protect push and lift exposure, for example by keeping push at half of
episodes or by adding obstacles without diluting the other terrains. It
needs its own pre-registration.

## 2026-12-06 — v20 obstacle continuation with push exposure protected (pre-registration)

**Disclosure.** This design was chosen after the v19 result was known. v19
raised single-box success but failed four of five pooled retention checks,
and its push regressions sat in the seeds with the smallest box gain.
v19 cut push exposure from 1/2 of episodes (v18) to 1/3. v20 tests whether
restoring it keeps the obstacle gain without the push cost.

**Hypothesis.** With push held at half of training episodes, 2.5 cm
obstacle exposure still improves held-out 3 cm single-box passage with
recovery in at least four of five seeds, and push retention against v18
holds. Two risks are stated in advance:

- Obstacle exposure drops from 1/3 (v19) to 1/4, so the box gain may
  shrink below v19's 3/5 wins.
- Forced lift regressed in v19 (+13.6 points) although the training swing
  perturbation was unchanged, and uneven exposure drops from 1/2 (v18) to
  1/4. Rebalancing push does not obviously address either.

**Intervention.** Use `walker_reward_v20_obstacle_push_protected` to
continue the five v18 final checkpoints (seeds 21–25) for 5M steps each.
It is a copy of v19 except the experiment name and one weight: push_180
weight 2, uneven 2.5 cm weight 1, obstacles 2.5 cm weight 1. In expectation
that is push 1/2, uneven 1/4, obstacles 1/4 of episode starts. Gait (0.31 s
cycle), training swing perturbation, reward, observation (37), physics and
PPO settings are unchanged from v18 and v19. Train sequentially by seed
with 24 CPU environments, from the seed-matched v18 checkpoint and
normalizer.

```bash
source .venv/bin/activate
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUNBUFFERED=1 python -m rl_framework.cli.main multi-seed \
  --config-name walker_reward_v20_obstacle_push_protected --seeds 21,22,23,24,25 --max-workers 1 \
  --resume 'outputs/walker_reward_v18_swing_perturbation_continuation/seed_{seed}/checkpoints/final_model.zip'
```

**Evaluation.** Compare the frozen v18 control (the adopted walker) with the
v20 final checkpoints. Also run the v19 final checkpoints on the same
episodes, as a reported mechanism comparison only; v19 enters no decision
rule. Use 200 stochastic episodes per policy, seed and condition, with fresh
paired episode seeds `8_000_000 + 1000 * seed + index`. Conditions, geometry
and definitions are v19's: the single 3 cm box (x 1.10–1.30 m) with its flat
arm, the randomized-spacing 2 cm, 3 cm and 10 cm courses, flat, uneven
2.5 cm, push_180, push_strong, push_timing, forced lift (dose 0.4, eight
steps), and the reverse pulse (dose 0.2) reported separately. Evaluation
uses frozen observation normalization and disables the training
perturbation. Freeze the evaluator and scorer before any policy runs on the
fresh block; smoke-test them only on an off-registration block.

**Pairing check, replaced.** v19's check required the box arm to match its
flat arm bitwise before the first reported contact manifold. Two of 2,000
replays failed it because Bullet's solver acts on near-contacts inside its
collision margin (1.3 mm and 3.1 mm) one tick before `getContactPoints`
reports them. v20 uses proximity instead: the box arm must match the flat
arm bitwise (action, observation, torso x, z and forward velocity) for every
control step before the first step at which `getClosestPoints(robot, box,
distance=0.02)` returns any point. 0.02 m is Bullet's default
contact-breaking threshold, roughly six times the larger v19 near-contact
distance. A replay that never comes within 0.02 m must match for the whole
episode. If any replay is still unmatched, the scorer does not refuse.
It scores each unmatched replay by its observed outcome, recomputes the
verdict with all unmatched replays counted as failures and again as
successes, and reports "unresolved" if the verdict (primary plus adoption)
differs between the three. This is the treatment registered for v19 on
2026-12-06, now fixed in advance.

**Decision rules.** v19's rules, unchanged, with v20 in place of v19:

- **Primary.** A single-box success requires both feet and torso past the
  far edge followed by 60 steps without a fall; every episode counts. Count
  a win when v20's 95% Wilson success interval lies entirely above v18's.
  The hypothesis holds at 4–5 wins, is refuted at 0–1, and is otherwise
  inconclusive.
- **Repeated course.** v20's 3 cm fall interval must lie entirely below
  v18's in at least 3/5 seeds.
- **Retention.** Flat: in at least 4/5 seeds, falls within +10 points of
  v18 and displacement at least 90% of v18, both in the same seed. For
  push_180, push_strong, push_timing, uneven and lift 0.4: the upper end of
  the 95% interval for the pooled paired fall difference v20 − v18 must be
  at most +5 points, and no seed's v20 fall interval may lie entirely above
  v18's. 2,000 bootstrap draws, RNG seed 0, resampling paired episodes
  within seed.
- **Adoption.** Adopt v20 only if the primary, repeated-course and all
  retention checks pass.

**Reported, not scored.** v20 − v19 pooled differences in single-box success
and in each push condition's falls, with the same bootstrap. These show
whether rebalancing traded box gain for push robustness. The reverse pulse,
first-contact type, post-crossing falls and course distance are reported
for all three policies.

The comparison measures the whole continuation: 5M more updates under a
different terrain proportion, not push weighting alone. The 3 cm height is
held out from 2.5 cm training, and no 10 cm claim is made.

**Smoke test.** The v20 environment was built from the config and reset 400
times from seed 8,021,000. Terrain draws were push 209, obstacles 106,
uneven 85 (52%, 27%, 21% against 50%, 25%, 25%). Twelve episodes of random
actions were stepped on all three terrains, with finite 37-D observations
and rewards. No policy was evaluated.

**Priors, stated before any v20 checkpoint exists:**

| Prediction | Prior |
|---|---|
| Primary holds (4–5 wins) | ~35%; obstacle exposure is lower than v19's, which won 3/5 |
| Primary refuted (0–1 wins) | ~20% |
| Repeated course passes (≥3/5) | ~45% |
| Flat retention passes | ~85% |
| All three push conditions pass retention | ~50% |
| Lift 0.4 passes retention | ~45%; v19's lift regression has no identified cause |
| Uneven passes retention | ~70% |
| v20 adopted | ~15% |
| Pooled v20 single-box success lies between v18's and v19's (reported) | ~60% |

## 2026-12-06 — v20: evaluator and scorer frozen (addendum)

This addendum leaves the v20 pre-registration above unchanged. It was
written before v20 training started, so no v20 checkpoint exists and no
policy has run on the registered block.

**Frozen at commit 39f2a18.** `scripts/walker_v20_evaluation.py` records the
test and `scripts/walker_v20_score.py` scores it. The evaluation runs once
per seed with default arguments: 200 episodes each for v18, v20 and v19 on
episode seeds `8_000_000 + 1000 * seed + index`.

```bash
source .venv/bin/activate
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH=scripts python scripts/walker_v20_evaluation.py \
  --seed 21 --out docs/experiments/v20_obstacle_push_protected_2026-12-06/v20_seed_21.json.gz
PYTHONPATH=scripts python scripts/walker_v20_score.py \
  --dir docs/experiments/v20_obstacle_push_protected_2026-12-06 \
  --out docs/experiments/v20_obstacle_push_protected_2026-12-06/scores.json
```

The transfer conditions, forced lift, reverse pulse, box geometry, crossing
and contact definitions reuse v19's code unchanged. The scorer imports
v19's constants, outcome classes and bootstrap. Only the pairing check and
its treatment are new.

**Readings fixed before results.**

1. **Proximity timing.** The evaluator calls `getClosestPoints(robot, box,
   distance=0.02)` after every physics tick inside a control step.
   `first_proximity_step` is the control step containing the first hit. The
   arms must match bitwise for steps 1 to `first_proximity_step − 1`.
   Settling ticks during reset are not checked; the robot starts about
   1 m from the box.
2. **Treatment scope.** Every unmatched replay of every policy gets the
   observed/fail/succeed treatment. Only v18's and v20's replays can change
   the verdict. A "succeed" replay that never crossed takes its end step as
   the crossing step, as in v19's deviation.
3. **v19's checkpoints are registered** by the hashes in
   `docs/experiments/v19_obstacle_continuation_2026-12-05/training_complete.txt`,
   and v18's by its adopted hashes. Any other checkpoint is refused. v20's
   checkpoint and normalizer are checked against `outputs/` when present,
   and no two policies may share a checkpoint.
4. **The verdict** is the primary verdict plus the adoption decision. The
   v20 − v19 comparisons are reported with the same bootstrap and enter no
   rule.

**Proximity check validated on already-seen v19 data.** I re-ran the two
replays that failed v19's manifold check, plus one control replay, with the
frozen proximity trace. These episodes are from the v19 block and their
outcomes were already disclosed, so this tests the check, not a policy.

| Replay | First proximity step | First manifold step | First divergent step | Proximity check |
|---|---|---|---|---|
| seed 21 v18, 6,021,195 | 77 | 78 | 77 | matched |
| seed 22 v19, 6,022,004 | 110 | 132 | 127 | matched |
| seed 23 v18, 6,023,000 | 74 | 76 | 76 | matched |

In all three, divergence starts at or after the first proximity step. In
seed 22 the arms diverged five steps before the first manifold, which the
v19 check missed.

**Smoke test.** v18 and v19 (seed 21) ran 2 episodes per condition on the
off-registration block 8,921,000. All four box replays matched, with
proximity 0–2 steps before the first manifold. This shows only that the
pipeline runs, so no rate is reported. v20 could not be smoke-tested
because it is not yet trained. The v19 evaluation took about 50–55 min per
seed for two policies. Three policies should take about 75–85 min per seed,
with five seeds in parallel.

The v20 priors stand as registered above.

## 2026-12-13 — Matched v18 and v20 repeated 3 cm course replay

**Observed.** Replayed 200 existing registered episodes per seed and
policy, seeds 21–25. Every layout matched across policies and every
episode reproduced its original steps, return, fall flag and displacement.
v20 cleared a mean 2.72 boxes against v18's 1.58. At box 1, conditional
clearance rose from 637/993 (64.1%) to 794/990 (80.2%). At boxes 2–4 it rose
from 672/1,070 (62.8%) to 1,216/1,621 (75.0%). v18's largest pre-clearance
fall count was box 1 (356). v20's was box 2 (200, compared with 194 at box
1). Front-face foot contact preceded 601 of v20's 778 pre-clearance falls.
Another 155 v20 episodes fell between boxes. Seed 23 cleared slightly fewer
boxes on average with v20 (2.25 → 2.13).

**Interpretation.** The conditional clearance gain was largest at box 1
under the registered comparison, with gains continuing through boxes 2–4.
v20 consequently reached more later obstacles. Falls before clearing the
next box remain more common than falls in the gaps. The later risk sets
differ by policy, and a contact before a fall does not identify its cause.
Use per-box entry and clearance alongside whole-course survival when
scoring the next arm. v18 remains the adopted walker.

The [experiment record](experiments/v20_repeated_course_replay_2026-12-13/README.md)
contains all five seed reports, the per-box summary, and launch provenance.

## 2026-12-13 — v21 matched 3 cm continuation with a frozen v18 teacher (pre-registration)

**Hypothesis.** Matching frozen v18's actions on push rollouts reduces
180 N push falls compared with an otherwise identical obstacle
continuation and preserves v18's push recovery. The repeated 3 cm course
is the obstacle objective. The prior replay found v20's largest
pre-clearance fall count at box 2 and gains continuing through boxes 2–4.

**Matched arms.** Both start from the same seed-matched v18 final model
and normalizer, seeds 21–25. Each adds 5M requested steps on CPU with 24
fixed workers: ranks 0–11 on the v18 180 N push schedule, 12–17 on v18
uneven terrain, and 18–23 on randomized-spacing repeated 3 cm boxes.
The budget rounds to a whole PPO rollout, so the design expects
2,500,608 push transitions per arm per seed. Both arms use v18's gait,
swing perturbation, reward, and PPO settings. Falls can change the
number of scheduled pulses actually encountered. Log pulse counts as
well as the exact transition counts.

The control uses ordinary PPO. The teacher arm takes four auxiliary Adam
steps (learning rate 0.0003, gradient norm cap 0.5) on each completed
rollout after PPO. The objective is mean `KL(v18 || candidate)` over
the Gaussian action distributions on push-worker observations, summed
across action dimensions. The teacher has frozen weights and its own
source normalizer. The candidate uses its current normalization.
Teacher updates apply neither to obstacle nor to uneven observations.

```bash
source .venv/bin/activate
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python scripts/walker_train_obstacle_teacher.py --seed 21 --arm control
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python scripts/walker_train_obstacle_teacher.py --seed 21 --arm teacher
```

Repeat sequentially for seeds 22–25. The config is
`walker_reward_v21_obstacle_matched`. The runner appends the arm name to
each output directory.

**Evaluation and decisions.** Freeze the evaluator and scorer before
running any policy on the fresh block `9_000_000 + 1000 * seed + index`.
Use 200 stochastic episodes per policy, seed, and condition, paired
against both the control arm and frozen v18. Use the randomized-spacing
repeated 3 cm course as the primary obstacle condition. The 3 cm height
is in training, so the test holds out course layouts. Report the number
of boxes cleared, clearance conditional on reaching each box, and falls
before crossing and between boxes.

- **Teacher effect.** Compare teacher minus control on 180 N falls.
  The hypothesis holds if the 95% paired interval is entirely below zero
  and v20-style push retention passes against v18 for all three push
  conditions. It is refuted if the interval is entirely at or above zero
  or any push-retention check fails. Otherwise it is inconclusive.
- **Obstacle gain.** A candidate passes if its repeated 3 cm fall
  interval lies entirely below v18's in at least 3/5 seeds.
- **Retention and adoption.** For each push condition, uneven, and
  forced lift (0.4), retain v20's +5 point upper bound and its rule
  against clear per-seed regression versus v18. Keep v20's flat rule
  for falls and displacement. Require obstacle gain and all retention
  checks for adoption. A teacher effect alone does not qualify.
- **Intervals.** Use 2,000 paired bootstrap draws within training seed
  with RNG seed 0 and the registered 95% Wilson seed comparisons.

**Smoke test.** Each seed-21 arm completed two 24-worker rollouts from
v18 in a scratch directory. Both supplied 6,144 push transitions.
The control encountered 46 scheduled pulses and the teacher arm 45.
The teacher update logged finite KL. No checkpoint was evaluated.

## 2026-12-14 — v21 matched obstacle continuation result

**Observed.** All ten training runs finished and supplied exactly
2,500,608 push transitions per seed and arm. The control encountered
93,297 push pulses and the teacher 93,433. The evaluator and scorer were
frozen at `ccba9d0`. Scoring verified the 15 checkpoint and normalizer
hash pairs, 200 fresh matched episodes per condition and seed, and equal
repeated-course layouts across the three policies.

**Teacher effect holds.** On 180 N pushes, the teacher had 50 falls and the
matched control 220 out of 1,000. Their paired difference was −17.0
percentage points (95% CI −20.0 to −14.1). The teacher passed all three
push retention checks against v18, as well as flat, uneven and forced
lift. The control failed the three push checks, uneven and forced lift.

**Obstacle gate fails for both arms.** Repeated 3 cm falls for
v18/control/teacher were 970/936/954 out of 1,000. Against v18, the
teacher's pooled change was −1.6 points (95% CI −3.2 to −0.1). The
teacher won 0/5 seeds and the control 1/5 against the 3/5 requirement.
Mean boxes cleared were 1.58/2.66/1.89. Neither arm is adopted. v18
remains the walker baseline.

**Interpretation.** The matched comparison supports using the auxiliary
teacher update to preserve push recovery. The control made more progress
on the obstacle course, and the teacher's gains were too small to pass
the course gate. The result motivates testing the balance between these
objectives in a separately registered arm.

The [experiment record](experiments/v21_obstacle_matched_2026-12-13/README.md)
includes the full summary, raw data and scorer output.

## 2026-12-14 — v20 obstacle continuation: registered result (recorded late)

**Disclosure.** v20 was trained on 2026-12-10 (`921bc34`). It was evaluated
and scored on 2026-12-13 with the evaluator and scorer frozen at `39f2a18`.
The scoring output was not committed at the time, and the registered result
was never entered here. The later entries (the v18/v20 repeated-course replay
and v21) were registered and run after this scoring. They cite its outcome.
This entry records the result as scored. The frozen scorer was re-run before
committing. It passed every provenance check and reproduced `scores.json`
byte for byte. Nothing was re-scored or re-analysed.

**Primary holds (4/5 seed wins). v20 is not adopted.** The full tables are
in `docs/experiments/v20_obstacle_push_protected_2026-12-06/README.md`.

| Rule | Result |
|---|---|
| Primary (single 3 cm box, success = cross + 60 steps) | wins in seeds 21, 22, 24, 25 → **holds** |
| Repeated 3 cm course | 1/5 (seed 21) → **fails** |
| Flat retention | 5/5 → passes |
| push_180 / push_strong / push_timing | +4.3 [+1.7, +6.8] / +3.6 [−0.4, +7.6] / +2.4 [−0.6, +5.3] points; seed 25 clearly worse in all three → **all fail** |
| Uneven 2.5 cm | +1.4 [−0.9, +3.7]; seeds 22 and 25 clearly worse → **fails** |
| Forced lift 0.4 | −1.1 [−3.7, +1.3] → passes |

Pairing: two replays were unmatched under the proximity check (seed 21 v19,
seed 25 v20). The verdict is identical under the observed, all-fail and
all-succeed treatments.

**What held.** Halving obstacle exposure relative to v19 did not cost box
passage. Pooled single-box success was 729/1,000 for both v20 and v19,
against 523/1,000 for v18. The v20 − v19 difference was 0.0 [−3.6, +3.6]
points. Restoring push to half of episodes recovered part of v19's push
regression: push_strong −5.0 [−9.2, −1.1] and push_timing −5.1 [−8.5, −2.0]
points against v19. Unlike v19, v20 passed forced-lift retention. It also
fell less than v18 on the reverse pulse (−9.3 points).

**What was refuted.** The assumption that protecting push exposure would
keep push and uneven retention within +5 points of v18. Pooled push
intervals still crossed +5. Seed 25 regressed clearly in every push
condition (for example, push_strong falls rose from 20 to 82) and on uneven
terrain. Seed 22 also regressed on uneven. The repeated 3 cm course did not
separate from v18 in 4 of 5 seeds. Pooled 3 cm course falls dropped by only
3.1 points, and most episodes still fell.

**Priors.** Of the nine stated priors, primary-holds (~35%), flat retention
(~85%) and lift retention (~45%) came true. Primary refuted (~20%), repeated
course (~45%), all push conditions (~50%), uneven (~70%) and adoption (~15%)
did not. Pooled v20 success fell between v18's and v19's (~60%) only at the
boundary: it equalled v19's.

**Decision.** v18 stays adopted. The follow-ups already on record are the
2026-12-13 repeated-course replay, which located v20's failures, and v21, a
push teacher with a matched control.

## 2026-12-14 — v22 push teacher with obstacles at a third of workers (pre-registration)

**Disclosure.** The requested arm was "v21's push teacher with v20's
push-protected mix". v21's teacher arm already trained on that mix: push,
uneven and obstacles at 2 : 1 : 1 with the same 180 N schedule. It differed
from v20 only in box height (3 cm against 2.5 cm) and fixed worker
assignment. It failed the repeated 3 cm course gate in 0/5 seeds. No arm
with obstacles at a quarter of training passed that gate (v20 1/5, v21
control 1/5, v21 teacher 0/5). v19, with obstacles at a third, passed 3/5 but
failed push and forced-lift retention. The owner therefore chose this
design, which raises obstacle exposure to a third and relies on the teacher
rather than exposure share to protect push recovery. All v18, v19, v20 and
v21 results above are known. This design is chosen after seeing them.

**Hypothesis.** With v21's frozen v18 push teacher protecting push
recovery, obstacle exposure can return to v19's third of training. The
teacher arm then passes the repeated 3 cm course gate against v18 while
keeping every retention check v21's teacher passed.

**Matched arms.** Config `walker_reward_v22_teacher_obstacle_third`, a copy
of `walker_reward_v21_obstacle_matched` except the name and
`terrain_worker_counts: [8, 8, 8]`. Ranks 0–7 run v18's 180 N push schedule,
ranks 8–15 run 2.5 cm uneven terrain, and ranks 16–23 run randomized-spacing
repeated 3 cm boxes. Each arm starts from the seed-matched v18 final model
and normalizer for seeds 21–25 and adds 5M requested steps (5,001,216
actual). Each arm and seed is expected to supply 1,667,072 push transitions.
The control uses ordinary PPO. The teacher arm uses v21's `PushTeacher`
callback unchanged: four Adam steps per completed rollout, learning rate
0.0003, gradient norm cap 0.5, mean summed `KL(v18 || candidate)` on
push-worker observations only. Gait, swing perturbation, reward, physics,
observation and PPO settings are v21's.

```bash
source .venv/bin/activate
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUNBUFFERED=1 python scripts/walker_train_v22.py --seed 21 --arm control
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUNBUFFERED=1 python scripts/walker_train_v22.py --seed 21 --arm teacher
```

Repeat sequentially for seeds 22–25. `scripts/walker_train_v22.py` differs
from the v21 launcher only in its config. The v21 launcher is left unchanged
because the frozen v21 evaluator imports its config constant.

**Confounds, stated in advance.** The arm changes two things at once
compared with v21's teacher. Obstacle exposure rises from 1/4 to 1/3, and
push exposure falls from 1/2 to 1/3, so each teacher update sees two thirds
as many push observations. Uneven exposure also rises from 1/4 to 1/3. The
control-versus-teacher contrast isolates the teacher within v22. The
v22-teacher-versus-v21-teacher contrast is reported only and measures the
mix change as a package.

**Evaluation.** Freeze the evaluator and scorer, and commit them, before
the first v22 training run starts. Run v18, the v22 control, the v22
teacher and the v21 teacher on the fresh block
`10_000_000 + 1000 * seed + index`. Use 200 stochastic episodes per
policy, seed and condition. Conditions and protocol are v21's: flat,
uneven, push_180, push_strong, push_timing, the randomized-spacing repeated
3 cm course with per-box trace, and forced lift at dose 0.4. Training
perturbations are disabled. The scorer verifies checkpoint and normalizer
hashes, episode seeds and counts, and identical course layouts across all
four policies.

**Decision rules.** These are v21's rules, with v22's teacher arm as the
candidate:

- **Primary: obstacle gate.** The teacher arm passes a seed when its 95%
  Wilson interval for repeated 3 cm course falls lies entirely below v18's.
  The hypothesis holds at 3–5 seeds, is refuted at 0–1 and is inconclusive
  at 2.
- **Retention against v18.** For push_180, push_strong, push_timing,
  uneven and forced lift 0.4, the upper end of the 95% interval for the
  pooled paired fall difference (teacher − v18) must be at most +5 points.
  No seed's teacher fall interval may lie entirely above v18's. For flat,
  at least 4/5 seeds must have falls within +10 points of v18 and
  displacement at least 90% of v18's, both in the same seed. Use 2,000
  paired bootstrap draws within training seed, RNG seed 0.
- **Adoption.** Adopt the v22 teacher only if the obstacle gate and every
  retention check pass. The control is a matched comparison and is not an
  adoption candidate. If it would pass every gate, report that and register
  a separate adoption decision.

**Reported, not scored.**

- Teacher − control on 180 N falls and on repeated 3 cm course falls. This
  gives the teacher's push benefit and its obstacle cost at this mix.
- v22 teacher − v21 teacher on course falls, mean boxes cleared and every
  retention condition. This gives the mix change under the teacher.
- Per-box reach and conditional clearance, falls before crossing and
  between boxes, and course displacement for all four policies.
- Push transitions, push pulses and final teacher KL for each run.

**Smoke test.** Each seed-21 arm completed two 24-worker rollouts from v18
in a scratch directory. Every worker kept its assigned terrain, as checked
by the callback on each step. Both arms supplied 4,096 push transitions.
The control encountered 30 scheduled pulses and the teacher 31. The
teacher update logged a finite KL of 0.0148. No checkpoint was evaluated.

**Priors, stated before any v22 checkpoint exists:**

| Prediction | Prior |
|---|---|
| Obstacle gate holds (≥3/5 seeds) | ~25%. v19 passed at this exposure without a teacher, but v21's teacher cut mean boxes cleared from 2.66 to 1.89 |
| Obstacle gate refuted (0–1/5) | ~50% |
| All three push retention checks pass | ~60%. The teacher passed all three in v21 with 1.5× more push data |
| Uneven, forced lift and flat retention all pass | ~65% |
| v22 teacher adopted | ~12% |
| Teacher − control 180 N falls interval entirely below 0 (reported) | ~85% |
| Control passes the obstacle gate (reported) | ~40% |
| v22 teacher clears more mean boxes than v21 teacher on the same episodes (reported) | ~65% |

### 2026-12-14 — v22: evaluator and scorer frozen (addendum)

Frozen at 53d853d, before any v22 training run started.

- `scripts/walker_v22_evaluation.py` is v21's evaluator with the policy set
  and episode block changed. It evaluates v18, the v22 control, the v22
  teacher and the v21 teacher on episodes `10_000_000 + 1000 * seed` onward,
  200 per condition, under the same seven conditions. The v21 module is
  unchanged.
- `scripts/walker_v22_score.py` applies the registered rules. It
  pins the v18 and v21-teacher hashes for every seed to v21's committed
  `checkpoints.json`, whose own sha256 is fixed in the scorer. It rejects a
  manifest where two policies share a checkpoint. It also rejects records
  whose provenance, episode seeds or course box layouts disagree. The control
  is judged under the same rules but is reported only
  (`control_would_pass_all`).

After training, from the repository root:

```
PYTHONPATH=scripts python scripts/walker_v22_evaluation.py \
  --manifest docs/experiments/v22_teacher_obstacle_third/checkpoints.json
PYTHONPATH=scripts python scripts/walker_v22_evaluation.py \
  --seed <21-25> --policy <v18|control|teacher|v21_teacher> \
  --out docs/experiments/v22_teacher_obstacle_third/seed_<seed>_<policy>.json.gz
PYTHONPATH=scripts python scripts/walker_v22_score.py \
  --dir docs/experiments/v22_teacher_obstacle_third
```

**Smoke test, off the registered block.** I ran seed 21 for 2 episodes at
base + 500 on all four policies. Control and teacher used the scratch smoke
checkpoints. All seven conditions completed. All four policies drew identical
course layouts, and the v21-teacher checkpoint prefix c4fb709e matched the
pin. The scorer accepted the records. Its 15 synthetic tests cover the
verdict thresholds, adoption, blocking by a clearly regressed seed, the flat
displacement rule, and rejection of a tampered manifest.

## 2026-12-15 — v22 push teacher with obstacles at a third of workers: result

**Verdict: refuted. The v22 teacher is not adopted and v18 remains adopted.**
The registered primary gate needed repeated 3 cm course falls to be below
v18's (Wilson CI entirely below) in at least 3/5 seeds. The teacher won 0/5.
The scorer's `primary.verdict` is `refuted` and `adopt_v22_teacher` is
`false`.

**Provenance.** Training ran 2026-12-15 from 14:40:59 to 19:26:59 UTC, with
both arms and seeds 21–25 run sequentially. Every run ended at 35,008,512
total timesteps with exactly the registered 1,667,072 push transitions. Push
pulses were 12,420–12,478 per run, so both arms got about the same exposure.
The manifest is `docs/experiments/v22_teacher_obstacle_third/checkpoints.json`.
Its v18 and v21-teacher entries match the pinned v21 manifest (sha256
`9d62818…381a`), and no checkpoint is shared between policies. The 20 frozen
evaluations (block `10_000_000 + 1000 * seed`, 200 episodes per condition)
all exited 0. Scores are in `scores.json` in the same directory.

**Teacher arm vs v18.** Pooled paired differences in fall-rate points
(negative means fewer falls than v18; 95% CI):

| Condition | Teacher − v18 | Control − v18 |
|---|---|---|
| flat | −0.6 [−1.6, +0.3] | +3.1 [+1.6, +4.6] |
| uneven | −2.1 [−4.2, −0.1] | +1.4 [−1.0, +3.9] |
| push_180 | +0.6 [−1.4, +2.7] | +11.3 [+8.6, +14.3] |
| push_strong | −0.3 [−4.3, +3.4] | +16.8 [+12.7, +20.8] |
| push_timing | −1.0 [−3.3, +1.4] | +12.2 [+9.3, +15.4] |
| obstacles_3cm | −0.6 [−2.3, +1.2] | −8.9 [−10.9, −6.9] |
| forced_lift | −2.5 [−4.9, −0.1] | +6.3 [+3.3, +9.2] |

The teacher passed every retention check, including flat at 5/5 seeds, but
its course fall rate was indistinguishable from v18's. Seeds 21, 24 and 25
fell in 200/200 course episodes, as v18 did. Mean boxes cleared (pooled over
1,000 episodes): v18 1.59, teacher 2.01, v21 teacher 1.89, control 3.53.

**Teacher arm vs v21 teacher (reported).** Every pooled difference is within
±1.5 points and every CI contains 0. Raising obstacle workers from 6 to 8
under the teacher changed nothing measurable.

**Control (reported only).** The control won the course gate in seeds 21 and
22 (inconclusive at 2/5). It is the only arm with a large course effect:
−8.9 points pooled, and 4.4 and 7.4 mean boxes cleared in those two seeds
against v18's 0.7 and 3.9. But it failed push_180, push_strong, push_timing,
uneven and forced_lift retention, with clearly regressed seeds in each. This
is the same trade-off v19–v21 showed.

**Teacher KL.** `experiment/push_teacher_kl` (TensorBoard) rose from about
0.01–0.02 at the start of each teacher run to 0.21–0.28 at the end. The
policy did move away from v18 on push states, but not in a way that changed
course behaviour.

**Interpretation.** Within the 5M-step budget, the push teacher holds the
policy near v18 everywhere, including on the course. Without the teacher,
obstacle learning happens but costs push robustness. A third of workers on
obstacles was not enough to change this. The question for any successor is
how to get the control's obstacle gain without its push loss: for example,
applying the teacher only on push states, or a later curriculum stage. Simply
adding more obstacle exposure under the current teacher is not it. Evidence
is in `docs/experiments/v22_teacher_obstacle_third/`.

## 2026-12-15 — v22 result: correction to the interpretation

The v22 result entry above suggested "applying the teacher only on push states"
as a successor. That is already the v22 design. `PushTeacher._match_actions`
in `scripts/walker_train_obstacle_teacher.py` collects observations from the
push workers only (`[: push_workers]`) and matches them to v18 after each
rollout. The KL reported there is also measured on push-worker states only.
The corrected reading: a teacher constraint restricted to push states still
left course behaviour at v18's level. The suppression of obstacle learning
therefore does not come from the teacher acting on obstacle states. Untested
candidates are interference through the shared network from the teacher's
separate Adam steps, and the teacher's strength (learning rate and updates per
rollout). The verdict (refuted, v18 stays adopted) is unchanged.

## 2026-12-15 — v23 quarter-strength push teacher (pre-registration)

**Disclosure.** Chosen after seeing every result above, in particular v22:
the full-strength teacher (four updates per rollout) held course behaviour at
v18's level (0/5 seeds, pooled −0.6 points). The v22 control learned the
course (−8.9 points, 2/5 seeds) but lost push robustness (+11 to +17 points
on the three push conditions). The owner asked for a successor that varies
the teacher's strength.

**Hypothesis.** A weaker push teacher sits between the two v22 arms. It keeps
enough of v18's push response to pass retention, and leaves enough freedom
for the obstacle learning the control showed. With that, it passes the
repeated 3 cm course gate against v18.

**Single new arm.** `scripts/walker_train_v23.py` trains `weak_teacher` on
v22's config (`walker_reward_v22_teacher_obstacle_third`, workers 8 push /
8 uneven / 8 repeated 3 cm boxes, unchanged). Outputs go under the experiment
name `walker_reward_v22_teacher_obstacle_third_weak_teacher`. Each seed
(21–25) starts from the seed-matched v18 final model and normalizer and adds
5M requested steps (5,001,216 actual, 1,667,072 push transitions). The
callback is v22's `PushTeacher` with **one** Adam step per completed rollout
instead of four. Learning rate 0.0003, gradient norm cap 0.5 and the push-only
`KL(v18 || candidate)` target are unchanged. The only code change to the
callback is an `updates_per_rollout` argument whose default (4) preserves
v21's and v22's behaviour. The v22 control (0 updates) and v22 teacher
(4 updates) are reused as matched comparisons, not retrained. They have the
same config, seeds and starting checkpoints, so with this arm they form a
three-point dose series.

```bash
source .venv/bin/activate
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUNBUFFERED=1 PYTHONPATH=scripts python scripts/walker_train_v23.py --seed 21
```

Repeat sequentially for seeds 22–25.

**Confounds, stated in advance.** "Strength" is varied through the number of
updates only. A lower learning rate at four updates is a different
weakening, and this experiment does not test it. The reused v22 arms were
trained on a different day under different machine load. PPO training here
is not bitwise reproducible across runs, so the dose comparison carries
run-to-run noise that a fresh matched control would share equally. One
point on the dose axis cannot locate an optimum. A refuted result means
"not at one quarter", not "no strength works".

**Evaluation.** Freeze the evaluator and scorer, and commit them, before the
first v23 training run starts. Run v18, the v22 control, the v22 teacher and
the v23 weak teacher on the fresh block `11_000_000 + 1000 * seed + index`,
which no earlier evaluation has used. Use 200 stochastic episodes per policy,
seed and condition. Conditions and protocol are v22's: flat, uneven,
push_180, push_strong, push_timing, the randomized-spacing repeated 3 cm
course with per-box trace, and forced lift at dose 0.4. Training
perturbations are disabled. The scorer pins the v18, v22-control and
v22-teacher hashes to v22's committed `checkpoints.json`. It verifies episode
seeds and counts, and identical course layouts across all four policies.

**Decision rules.** These are v22's rules, with the v23 weak teacher as the
candidate:

- **Primary: obstacle gate.** The weak teacher passes a seed when its 95%
  Wilson interval for repeated 3 cm course falls lies entirely below v18's.
  The hypothesis holds at 3–5 seeds, is refuted at 0–1 and is inconclusive
  at 2.
- **Retention against v18.** For push_180, push_strong, push_timing, uneven
  and forced lift 0.4, the upper end of the 95% interval for the pooled
  paired fall difference (weak teacher − v18) must be at most +5 points. No
  seed's weak-teacher fall interval may lie entirely above v18's. For flat,
  at least 4/5 seeds must have falls within +10 points of v18 and
  displacement at least 90% of v18's, both in the same seed. Use 2,000 paired
  bootstrap draws within training seed, RNG seed 0.
- **Adoption.** Adopt the v23 weak teacher only if the obstacle gate and
  every retention check pass. The two v22 arms are comparisons, not
  adoption candidates.

**Reported, not scored.**

- The dose series (control, weak teacher, v22 teacher) on course falls, mean
  boxes cleared and push_180 falls, as pooled differences from v18.
- Weak teacher − v22 control and weak teacher − v22 teacher on every
  condition.
- Per-box reach and conditional clearance, falls before crossing and between
  boxes, and course displacement for all four policies.
- Push transitions, push pulses and the final `experiment/push_teacher_kl`
  for each run.
- On the new block, whether the v22 control and v22 teacher reproduce their
  v22 verdicts (a check on block-to-block noise).

**Smoke test.** Seed 21 completed two 24-worker rollouts from v18 in a scratch
directory. Every worker kept its assigned terrain. There were 4,096 push
transitions and 30 pulses, and the single teacher update logged a finite KL
of 0.0508. The v22 four-update smoke run logged 0.0148, so the weaker
constraint shows up as intended. No checkpoint was evaluated.

**Priors, stated before any v23 checkpoint exists:**

| Prediction | Prior |
|---|---|
| Obstacle gate holds (≥3/5 seeds) | ~20%. The control reached only 2/5 with no teacher at all |
| Obstacle gate refuted (0–1/5) | ~55% |
| All three push retention checks pass | ~40% |
| Uneven, forced lift and flat retention all pass | ~50% |
| v23 weak teacher adopted | ~8% |
| Weak teacher's pooled course difference from v18 lies between the control's and the v22 teacher's (reported) | ~65% |
| Weak teacher's pooled push_180 difference lies between the two v22 arms' (reported) | ~70% |

### 2026-12-15 — v23: evaluator and scorer frozen (addendum)

Frozen at 678af16, before any v23 training run started.

- `scripts/walker_v23_evaluation.py` is v22's evaluator with only the policy
  set and episode block changed. It evaluates v18, the v22 control, the v22
  teacher and the v23 weak teacher on episodes `11_000_000 + 1000 * seed`
  onward, 200 per condition, under the same seven conditions. The v22 module
  is unchanged.
- `scripts/walker_v23_score.py` applies the registered rules using v22's
  `judge`, `per_seed_scores` and `gate_verdict`, imported unchanged. It pins
  the v18, v22-control and v22-teacher hashes for every seed to v22's
  committed `checkpoints.json`, whose own sha256 (`3b198751…a8f7c`) is fixed
  in the scorer. It rejects a manifest in which two policies share a
  checkpoint, and records whose provenance, episode seeds or course layouts
  disagree. The v22 arms are judged under the same rules and reported only,
  together with the dose series (control, weak teacher, v22 teacher) on
  course falls, push_180 falls and mean boxes cleared.

After training, from the repository root:

```
PYTHONPATH=scripts python scripts/walker_v23_evaluation.py \
  --manifest docs/experiments/v23_weak_teacher/checkpoints.json
PYTHONPATH=scripts python scripts/walker_v23_evaluation.py \
  --seed <21-25> --policy <v18|control|teacher|weak_teacher> \
  --out docs/experiments/v23_weak_teacher/seed_<seed>_<policy>.json.gz
PYTHONPATH=scripts python scripts/walker_v23_score.py \
  --dir docs/experiments/v23_weak_teacher
```

**Smoke test, off the registered block.** Seed 21 ran for 2 episodes at
base + 500 on all four policies, with the weak teacher pointed at the scratch
training-smoke checkpoint. All seven conditions completed, all four policies
drew identical course layouts, and the v18, control and teacher hash
prefixes (89a96c67, 4421303f, bfad1298) matched v22's manifest. The scorer's
16 synthetic tests cover the verdict thresholds, adoption, the dose-series
report, blocking by a clearly regressed seed, the flat displacement rule,
rejection of an unregistered v18 or v22 control, shared checkpoints,
mismatched course layouts and a tampered v22 manifest.

## Walker numerical failure handling

A review probe sent an action with one NaN to the walker. The previous
observation guard returned a finite observation, but the same transition
carried a NaN reward into the rollout. The walker now rejects malformed or
non-finite actions before advancing physics. A non-finite solver reading
ends the episode with the last valid observation and a finite fall penalty.
Regression tests inject both bad actions and non-finite solver readings.
In a smoke test, the walker matched the baseline observations, rewards, and
episode boundaries over 207 steps across three seeds on uneven terrain with
sensor noise and action latency. This was a replay check, with no training
comparison.

## Seeded replay across episodes

Replaying from the same seed after other episodes exposed two sources of
history in the walker. The gait tracker carried forward its mid-stance
contact-point slip sum and count. PyBullet could also produce a different
initial observation when reset reused a world with prior contacts. The gait
tracker now clears both counters per episode. An explicit seed rebuilds
the world in the walker's own client. Unseeded resets still reuse pooled
terrain and robot bodies. Regression traces compare observations, rewards,
episode boundaries and telemetry across separate and reused environments.
The replay smoke test matched all 2,880 reference transitions across 36 seeds.
Past mid-stance contact-point slip summaries may include earlier episodes.

### 2026-12-20 — v23 quarter-strength push teacher: result (gate holds, adopted by the registered rule)

Evaluated with the frozen evaluator and scorer, run against a pinned checkout
of c8f3a74. Commit 1913557 (2026-12-18) changed seeded resets to rebuild the
PyBullet world. On master, the episodes would differ from those v22 was scored
on and from the env v23 trained in. Evidence:
`docs/experiments/v23_weak_teacher/` (manifest, 20 evaluations,
`scores.json`). All 20 evaluations exited rc=0, from 19:00:52 to 19:55:22 UTC.

- Course gate: **holds**. The Wilson CI is entirely below v18's on seeds 21,
  22 and 23 (3/5).
- Pooled differences in fall rate vs v18, in points (negative = fewer falls):
  flat −1.8 [−3.1, −0.6], uneven −1.8 [−3.7, 0.0],
  push_180 −2.3 [−4.3, −0.2], push_strong −11.0 [−14.8, −7.4],
  push_timing −2.8 [−5.0, −0.6], obstacles_3cm −7.5 [−9.4, −5.6],
  forced_lift −2.8 [−4.8, −0.8].
- Every retention check passed (flat on 5/5 seeds; no clearly regressed seed
  on any other condition). `adopt_v23_weak_teacher: true`.
- Training: teacher KL ended at 2.25–2.85, about 10× v22's teacher.

The pre-registration put adoption at about 8%. This is the first teacher dose
to beat v18 on the course without losing push robustness. Two seeds did not
win the course, so the effect is real but not uniform. The dose-series and
teacher-comparison numbers are in `scores.json` under `reported` and have not
yet been written up here.

### 2026-12-20 — v23: dose series and adoption

The teacher dose series (updates per rollout: 0 = v22 control,
1 = v23, 4 = v22 teacher) from `scores.json`. Each row is the pooled change
in fall rate vs v18, in points, with the mean number of boxes cleared on the
repeated 3 cm course (v18: 1.60).

| Dose | obstacles_3cm | push_180 | push_strong | forced_lift | boxes |
|---|---|---|---|---|---|
| 0 (control) | −10.9 [−13.0, −8.8] | +12.0 [+9.1, +15.0] | +13.1 | +10.8 | 3.52 |
| 1 (v23) | −7.5 [−9.4, −5.6] | −2.3 [−4.3, −0.2] | −11.0 | −2.8 | 2.93 |
| 4 (teacher) | −2.7 [−4.2, −1.1] | −0.8 [−2.9, +1.4] | +0.0 | +0.4 | 1.98 |

The obstacle gain shrinks monotonically with teacher strength, as
pre-registered. Push robustness does not: one update per rollout already keeps
every push condition at or better than v18. v23 is better than the full
teacher on push_strong (−11.0 [−14.6, −7.4]), course (−4.8 [−6.9, −2.8]) and
forced lift (−3.2 [−5.1, −1.2]). It keeps about 70% of the control's course
gain (+3.4 [+0.9, +5.9] more falls than control) and avoids every one of the
control's push regressions (push_strong −24.1, push_timing −19.8 points).

The push_strong gain over v18 was not predicted, and it is a reported
comparison, not a registered hypothesis. It should be replicated before it is
cited as a property of v23.

**v23 is adopted as the walker base, replacing v18.** Checkpoints:
`outputs/walker_reward_v22_teacher_obstacle_third_weak_teacher/seed_<s>/checkpoints/final_model.zip`,
backed up with SHA256SUMS under
`~/checkpoint_backups/MLenvironment/walker_reward_v22_teacher_obstacle_third_weak_teacher/`.
The backed-up hashes match the evaluation manifest. Like v18, v23 is scored
under the v22 config with the evaluation envs dropping training-only
perturbations.

## 2026-12-20 — v23 push_strong replication (pre-registration)

**Question.** v23 (one teacher update per rollout) cut push_strong falls by
11.0 points vs v18 ([−14.8, −7.4]; 5/5 seeds lower, 3 Wilson-separated:
21, 22, 25). That comparison was reported, not registered. Does it replicate
on episodes neither policy has been scored on?

**Design.** Evaluation only, with no training. The checkpoints are fixed:
v18 and v23 (`walker_reward_v22_teacher_obstacle_third_weak_teacher`), seeds
21–25, with the hashes in `docs/experiments/v23_weak_teacher/checkpoints.json`.
The v22 teacher (4 updates) is evaluated as a reported reference.

- Fresh episode block: `12_000_000 + 1000·seed`, unused by any earlier study.
- 400 episodes per seed and condition (v23 used 200), stochastic actions, as
  in every earlier walker evaluation.
- Conditions: push_strong (240 N, the primary), plus push_180 and push_timing
  (reported). Push terrain definitions are `walker_v14_evaluation.TERRAINS`,
  unchanged.
- Env code: **current master**, pinned at the commit that freezes the tools.
  This deliberately differs from v23's evaluation, which ran against c8f3a74.
  The adopted policy is characterised in the env that will be used from now
  on, which includes 1913557's per-seed world rebuild. Both policies are paired
  under the same env, so the comparison stays fair. A pass shows the gain
  holds on fresh episodes and survives the env change. A failure cannot by
  itself tell those two apart, and the ledger will say so.

**Hypothesis H-strong.** v23 falls less than v18 under 240 N pushes.

**Decision rule** (pooled paired difference v23 − v18 on push_strong, same
`difference` routine as v21–v23):

- **Holds:** upper 95% CI < 0, and v23 has fewer falls than v18 in ≥ 4/5
  seeds.
- **Refuted:** the point estimate is ≥ 0, or the upper CI is ≥ +2 points.
- **Inconclusive:** anything else.

Also reported, with no decision attached: the effect size against the
original −11.0, push_180 and push_timing differences, per-seed Wilson
intervals, and the v22 teacher's differences.

**Consequence.** v23's adoption does not depend on this. It passed its own
registered rules. If H-strong holds, push_strong robustness is cited as a
property of v23. If it is refuted or inconclusive, the ledger records the
original −11.0 as unreplicated and STATUS stops quoting it.

**Priors.** Holds ~65%, inconclusive ~20%, refuted ~15%. The original effect
was 5/5 seeds with a CI well clear of 0, but it was found among 7 reported
conditions, so some shrinkage is expected. My point estimate for the
replication is about −7 points.

**Next.** Build `scripts/walker_v23r_evaluation.py` and
`scripts/walker_v23r_score.py` from the v23 tools, with tests and smoke runs.
Freeze them in one commit and record the freeze here before any full
evaluation. Pre-registered at 1922c76.

### 2026-12-21 — v23 push_strong replication: evaluator and scorer frozen (addendum)

`scripts/walker_v23r_evaluation.py` and `scripts/walker_v23r_score.py` are
frozen at 596d5f5, before any registered episode was run. The pre-registration
was committed at 0053596; the entry's last line names its parent, 1922c76.

- Checkpoints are pinned to v23's manifest by sha256 (c3b749f8…), so no new
  manifest is written.
- The env is pinned to the `src/` and `scripts/` trees at 596d5f5. Later
  docs-only commits leave those trees unchanged. Every output records its
  commit. The evaluator refuses uncommitted changes under `src/` or
  `scripts/`, and the scorer rejects evaluations from different commits, so
  nothing may be committed while the evaluations run.
- "Fewer falls" in the 4/5-seed rule is a strict raw count. The refutation
  conditions are checked first.

Commands (`PYTHONPATH=scripts`, seeds 21–25, policies v18, weak_teacher and
teacher; 15 evaluations):

- `python scripts/walker_v23r_evaluation.py --seed <seed> --policy <policy> --out docs/experiments/v23_push_strong_replication/seed_<seed>_<policy>.json.gz`
- `python scripts/walker_v23r_score.py --dir docs/experiments/v23_push_strong_replication`

Smoke run: seed 21, 2 episodes per condition at base + 500 (outside the
registered block), all three policies. Every condition ran and the hashes
matched the manifest. Gate: 780 passed, 85.95% coverage; ruff, policy check
and mypy clean.

## 2026-12-22 — v23 push_strong replication: result — H-strong holds, at about half the original size

All 15 evaluations ran 2026-12-21 (19:48–20:19Z, all rc=0) at f58b3b5, whose
`src/` and `scripts/` match the freeze (596d5f5). Scored 2026-12-22 with the
frozen scorer and no deviations.

**Verdict: holds.** Pooled v23 − v18 on push_strong is **−5.4 points,
95% CI [−7.95, −2.75]**, and v23 has fewer falls in 4/5 seeds.

push_strong falls out of 400:

| Seed | v18 | v23 | v22 teacher | v23 − v18 (points) |
|---|---|---|---|---|
| 21 | 171 | 135 | 156 | −9.0 |
| 22 | 166 | 136 | 179 | −7.5 |
| 23 | 125 | 127 | 113 | +0.5 |
| 24 | 81 | 68 | 82 | −3.25 |
| 25 | 50 | 19 | 58 | −7.75 |
| Pooled | 29.65% | 24.25% | 29.4% | −5.4 |

Reported, with no decision attached (points):

| Condition | v23 − v18 | v22 teacher − v18 | v23 − v22 teacher |
|---|---|---|---|
| push_180 | −2.2 [−3.5, −0.9] | −0.25 [−1.75, +1.2] | −1.95 [−3.3, −0.6] |
| push_strong | −5.4 [−7.95, −2.75] | −0.25 [−2.95, +2.35] | −5.15 [−7.65, −2.45] |
| push_timing | −4.1 [−5.75, −2.45] | −1.4 [−3.15, +0.4] | −2.7 [−4.25, −1.15] |

**What this supports.**

- The direction replicates on fresh episodes under current master. The size
  does not: −5.4 is 49% of the original −11.0, and −11.0 lies outside the new
  CI. **Cite −5.4, not −11.0.**
- Some shrinkage was expected, because push_strong was picked out as the
  largest of seven reported differences. The env also changed (1913557). This
  study cannot separate the two.
- It passed the seed rule with nothing to spare. Seed 23 shows no gain, and
  only seed 25's Wilson intervals separate (originally 21, 22 and 25).
- The registered CI resamples episodes within these five seeds, so it does not
  cover variation between training seeds. A post-hoc t interval over the five
  seed differences is [−10.3, −0.5]: still below 0, but only just.
- The v22 teacher (4 updates) again matches v18 on push_strong, so the gain is
  specific to the one-update arm. Why a weaker teacher does better than a
  stronger one here is untested.

**Prior check.** Holds was given 65%, with an expected effect of about −7.

**Consequence.** As registered, push_strong robustness is now cited as a
property of v23, at the replicated size. v23 stays the walker base.
Evidence: `docs/experiments/v23_push_strong_replication/`.

### 2026-12-22 — Why does seed 23 show no push_strong gain? (post-hoc, interim)

Exploratory analysis of saved data; nothing here was registered, and no
verdict changes. It compares the same v18 and v23 checkpoints on the original
v23 block (200 episodes per seed) and the replication block (400).

push_strong, v23 − v18 in points, paired, ± 1 SE. "Combined" weights the two
blocks by inverse variance:

| Seed | Original | Replication | Combined |
|---|---|---|---|
| 21 | −22.5 ± 4.3 | −9.0 ± 3.3 | −13.9 ± 2.6 |
| 22 | −13.0 ± 4.7 | −7.5 ± 3.3 | −9.3 ± 2.7 |
| 23 | −5.5 ± 4.7 | +0.5 ± 3.3 | −1.5 ± 2.7 |
| 24 | −5.5 ± 4.0 | −3.2 ± 2.7 | −4.0 ± 2.2 |
| 25 | −8.5 ± 2.6 | −7.8 ± 2.0 | −8.0 ± 1.6 |

**The gain differs between seeds.** Cochran's Q (4 df) gives p = 0.16 on the
replication alone, 0.024 on the original block and **0.008 combined**.

**That is not evidence that seed 23 alone is the exception.**

- Seed 21's large gain contributes more than seed 23's small one: without
  seed 21, p = 0.086; without seed 23, p = 0.037.
- Seed 23 against the other four is z = 2.3 (p = 0.02). It was picked because
  it was lowest, so with five seeds to pick from this is weak evidence.
- Seed 23 is not separated from seed 24, or from zero. A small gain remains
  possible.
- The blocks ran on different env code (before and after 1913557), and the
  original block is where the gain was first noticed.

**Explanations the evidence rules out or counts against.**

- *Episode sampling noise as the whole explanation for the spread between
  seeds:* unlikely (p = 0.008, above). It is not excluded for seed 23 itself.
- *Less push training:* ruled out. Push transitions are identical across seeds
  and push pulses match to within 0.3%.
- *A visibly abnormal training run:* not seen. Averaged over the last fifth of
  training, seed 23's teacher KL (2.25; seeds 2.20–2.60) and clip fraction
  (0.459; 0.438–0.463) are within the seeds' range. So is its drop in training
  fall rate from the first fifth to the last (13 points; 7–16).
- *v18 seed 23 had no room to improve:* counted against. It fell 125/400,
  the middle of the five, while seeds 24 (81) and 25 (50) started lower and
  still fell less under v23.

**Still open.** A diagnostic was running when this was written: push_strong
for v18 and v23's five checkpoints per seed, with the state at each push, on
episodes from 90,000,000 (not a registered block). It asks whether:

1. seed 23 gained partway through training and lost it by the final checkpoint;
2. gains for some push directions or stances are offset by losses for others.

No cause has been identified. v23 stays the walker base.

### 2026-12-22 — Seed 23 diagnostic: result — the missing gain does not repeat (post-hoc)

This is the diagnostic left open in the entry above. It ran push_strong with
v18 and final v23 at 400 paired episodes per seed, and v23's four earlier
checkpoints at 200, on episodes from 90,000,000 + 10,000·seed. `src/` and
`scripts/` were identical to the replication's. It is exploratory: no
decision rule was registered.

**Seed 23 improves on these episodes: 137 → 97 falls out of 400,
−10.0 ± 3.0 points.** v23 − v18, paired, ± 1 SE:

| Seed | Original (200) | Replication (400) | Diagnostic (400) | Combined |
|---|---|---|---|---|
| 21 | −22.5 ± 4.3 | −9.0 ± 3.3 | −14.2 ± 3.2 | −14.1 ± 2.0 |
| 22 | −13.0 ± 4.7 | −7.5 ± 3.3 | −11.8 ± 3.4 | −10.2 ± 2.1 |
| 23 | −5.5 ± 4.7 | +0.5 ± 3.3 | −10.0 ± 3.0 | −5.3 ± 2.0 |
| 24 | −5.5 ± 4.0 | −3.2 ± 2.7 | −6.5 ± 2.9 | −4.9 ± 1.8 |
| 25 | −8.5 ± 2.6 | −7.8 ± 2.0 | −7.8 ± 2.2 | −7.9 ± 1.3 |
| Mean | −11.0 | −5.4 | −10.1 ± 1.3 | |

**Conclusion.** Seed 23 has a gain, of ordinary size: close to seed 24's, and
not separated from the other four (z = 1.6). The replication's +0.5 was
probably mostly an unlucky draw of episodes, which the entry above had not
excluded. The spread between seeds remains (Q, 4 df, p = 0.005), with seed 21
at the large end.

**Both open explanations fail.**

- *Gained, then lost by the final checkpoint:* refuted. At about 1M-step
  intervals seed 23 is −6.5, −5.5, −6.5, −3.0 (each ± 4–5), then −10.0.
- *Offsetting gains and losses:* not seen. Falls per push drop 2.3 ± 1.0
  points for pushes in each direction, and no stance or stance × direction
  group gets worse.

**Side findings.**

- The pooled effect here (−10.1) is larger than the replication's (−5.4;
  z = 2.5) on the same code and checkpoints. So the env change (1913557) is
  not needed to explain the replication's shrinkage, and episode blocks vary
  more than their SEs suggest. −5.4 stays the cited, registered figure, but it
  may be conservative.
- In seeds 21–23, v18's weakest case is a push toward +y with only the right
  foot down (11–20% falls per push). v23 lowers it to 7–13%, still the
  weakest or close to it.

No verdict changes, and nothing here argues for treating seed 23 differently
in v24. Evidence and script: `docs/experiments/v23_seed23_push_diagnostic_2026-12-22/`.

## 2026-12-22 — v24: another 5M steps with the quarter-strength push teacher (pre-registration)

**Question.** v23 added 5M steps to v18 and gained on the repeated 3 cm
course without losing push recovery. Does a second 5M steps under the same
settings extend the course gain, and does push recovery still hold?

**Design.** One new arm, seeds 21–25. Each seed starts from its v23 final
model and normalizer (`walker_reward_v22_teacher_obstacle_third_weak_teacher`,
35,008,512 steps, hashes in `docs/experiments/v23_weak_teacher/checkpoints.json`)
and adds 5M requested steps. Unchanged from v23: the v22 config, workers
(8 push / 8 uneven / 8 repeated 3 cm boxes), PPO learning rate (constant
0.0003), and one teacher Adam step per rollout (0.0003, gradient norm cap
0.5, push workers only). Outputs go under the new experiment name
`walker_reward_v24_weak_teacher_continuation`. Only the final checkpoint is a
candidate.

**The teacher stays v18.** The loss is still `KL(v18 || candidate)`, with v18's
own normalizer. This keeps training steps as the only intended change.
Copying v23's launcher with v23 as `source` would silently make v23 the
teacher, because one path sets both roles there. The v24 launcher must pass
the resume model and the teacher separately, and a test must check it. A v23
teacher is a different experiment. The cost of this choice is that v18 is the
weaker policy on push_strong, so the loss may pull against v23's gain there.

**Evaluation.** Policies v18, v23 and v24, on current master. Two fresh
episode blocks, `13_000_000 + 1000 * seed` and `14_000_000 + 1000 * seed`,
with 200 stochastic episodes per policy, seed, condition and block (400 in
total). Two blocks because the seed 23 diagnostic found that blocks differ by
more than their SEs suggest. Conditions and protocol are v23's: flat, uneven,
push_180, push_strong, push_timing, the randomized-spacing repeated 3 cm
course with per-box trace, and forced lift at dose 0.4. All outputs must come
from one commit with clean `src/` and `scripts/`.

**Primary metric: boxes cleared, not course falls.** This departs from v23's
gate. It was chosen from v23's saved evaluation, before any v24 checkpoint
exists. v23 falls in 199 of 200 course episodes on seeds 24 and 25, so falls
can barely show a gain there. Mean boxes cleared still separates policies
(v23 − v18: +2.27, +2.15, +1.24, +0.49, +0.46 for seeds 21–25). Course falls
are kept as a guard below.

**Decision rules.** The reference is v23, the current base. Intervals are 95%
from 2,000 paired bootstrap draws within seed (RNG seed 0), over both blocks
together unless stated.

- **Primary: course gate.** A seed wins when the interval for its mean paired
  difference in boxes cleared (v24 − v23) is entirely above 0, and loses when
  it is entirely below 0.
  - *Holds:* at least 3/5 seeds win, no seed loses, the pooled difference is
    at least +0.3 boxes, and it is above 0 in each block separately.
  - *Refuted:* 0–1 seeds win, or the pooled difference is ≤ 0.
  - *Inconclusive:* anything else. Refutation is checked first.
- **Retention.** For push_180, push_strong, push_timing, uneven, forced lift
  and course falls, the upper end of the interval for the pooled paired fall
  difference (v24 − v23) must be at most +5 points, and no seed's v24 Wilson
  interval may lie entirely above v23's. For flat, at least 4/5 seeds must
  have falls within +10 points of v23 and displacement at least 90% of v23's,
  both in the same seed.
- **Adoption.** v24 replaces v23 only if the course gate holds and every
  retention check passes. Otherwise v23 stays the base.

The +0.3 floor is about a quarter of v23's own gain over v18 (+1.32). Below
that, 5M more steps is not worth a change of base even if the gain is real.

**Reported, not scored.** v24 − v18 and v23 − v18 on every condition; every
pooled difference per block; per-box reach and clearance; course
displacement; push transitions, pulses and final teacher KL. The v24 − v18
push figures matter because small losses allowed at each generation can add
up.

**Confounds, stated in advance.**

- There is no matched arm. A pass shows that this continuation improved v23,
  not that the teacher was needed for it: v22's control also gained on the
  course with no teacher, at the cost of push recovery.
- Training code has changed since v23 trained at c8f3a74 (notably 1913557,
  seeded resets, and ba2e820, non-finite guards). v24 trains on current
  master, so steps are the only intended change but not the only one.
- Resuming reseeds the run with the same seed number, as every continuation
  here has. Worker reset streams therefore restart from the same seeds v23
  used. The optimizer for the teacher loss also starts fresh.
- The intervals cover episodes within these five training seeds, not
  variation between training seeds.
- KL to v18 had reached 2.25–2.85 by the end of v23. If it keeps growing, the
  teacher's hold on push recovery may weaken.

**Priors, stated before any v24 checkpoint exists:**

| Prediction | Prior |
|---|---|
| Course gate holds | ~50% |
| Course gate refuted | ~25% |
| All three push retention checks pass | ~60% |
| Uneven, forced lift, course falls and flat retention all pass | ~70% |
| v24 adopted | ~30% |
| Final teacher KL is higher than v23's in ≥ 3/5 seeds (reported) | ~65% |

**What follows each outcome.** *Adopted:* v24 becomes the base. *Course gate
holds but push retention fails:* v23 stays, and the next question is teacher
strength or teacher identity, not more steps. *Refuted:* this mix has
plateaued by v23, and the next change is to the training mix or the box
height. *Inconclusive:* v23 stays, with no extra seeds or episodes added to
v24 to rescue it.

**Next.** Build the launcher, evaluator and scorer with tests and a smoke run,
then freeze them in one commit and record it here. No v24 training starts
before that. Nothing has been built or trained yet.

### 2026-12-23 — v24: launcher, evaluator and scorer frozen (addendum)

Frozen at 9862ce6, before any v24 training run. The rules are those registered
above, unchanged.

- `scripts/walker_train_v24.py` resumes from v23 and gives `PushTeacher` v18
  as a separate path. It checks both against v23's committed manifest
  (c3b749f8…) and refuses uncommitted changes under `src/` or `scripts/`. A
  test checks that the two paths differ and are the right way round.
- `scripts/walker_v24_evaluation.py` uses v23's conditions and protocol on
  v18, v23 and v24, one output per policy, seed and block (30 in total). Each
  records its commit.
- `scripts/walker_v24_score.py` pins v18 and v23 to v23's manifest. It rejects
  mixed commits, wrong episode seeds, differing course layouts and shared
  checkpoints.
- Final teacher KL, push transitions and pulses are read from the training
  logs at write-up. The scorer does not cover them.

Training, one seed at a time (21–25):

```
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUNBUFFERED=1 PYTHONPATH=scripts \
  python scripts/walker_train_v24.py --seed <seed>
```

Then, with no commits while the evaluations run:

```
PYTHONPATH=scripts python scripts/walker_v24_evaluation.py \
  --manifest docs/experiments/v24_weak_teacher_continuation/checkpoints.json
PYTHONPATH=scripts python scripts/walker_v24_evaluation.py \
  --seed <seed> --policy <v18|v23|v24> --block <13000000|14000000> \
  --out-dir docs/experiments/v24_weak_teacher_continuation
PYTHONPATH=scripts python scripts/walker_v24_score.py \
  --dir docs/experiments/v24_weak_teacher_continuation
```

**Smoke runs (seed 21).** Training completed two 24-worker rollouts in a
scratch directory, with 4,096 push transitions and 31 pulses. The first logged
teacher KL was 2.41, in line with v23's final 2.25–2.85, as expected with v18
as teacher; with v23 as teacher it would start near 0. Evaluation ran 2
episodes per condition at base + 500 in both blocks for all three policies,
with v24 pointed at the smoke checkpoint. All seven conditions ran and course
layouts matched. No result was scored. Gate: 812 passed, 86% coverage; ruff,
policy check and mypy clean.

### 2026-12-24 — v24: training complete (addendum)

All five seeds trained at 43faf25 (frozen tools, 9862ce6). Each ran from
35,008,512 to 40,009,728 steps in one run with 813 teacher updates. Weights and
normalizers are finite, and the v18 and v23 sources match v23's manifest.
Nothing has been evaluated.

| Seed | Teacher KL, last | Teacher KL, mean of last 20 | v23, mean of last 20 | Push transitions | Push pulses |
|---|---|---|---|---|---|
| 21 | 2.25 | 2.48 | 2.40 | 1,667,072 | 12,462 |
| 22 | 3.47 | 3.26 | 2.81 | 1,667,072 | 12,471 |
| 23 | 3.13 | 2.96 | 2.41 | 1,667,072 | 12,479 |
| 24 | 3.56 | 3.40 | 2.63 | 1,667,072 | 12,479 |
| 25 | 2.69 | 2.82 | 2.25 | 1,667,072 | 12,491 |

Over the last 20 updates every seed sits further from v18 than v23 did. One
update per rollout did not hold the KL level over a second 5M steps. This does
not say whether behaviour improved or regressed.

**Interruptions.** Two launches of seed 21 were killed by systemd-oomd under
memory pressure, before any checkpoint was saved, and seed 21 restarted from
v23. 24 workers use about 10.5 GB. After seed 22 the launcher refused seed 23
because of an unrelated uncommitted file under `scripts/`. Seeds 23–25 ran from
a clean detached worktree of the same commit. Details are in
`docs/experiments/v24_weak_teacher_continuation/training_launch.txt`.

The evaluation manifest is `checkpoints.json` in the same directory (sha256
027f8e27…). Final models are backed up with SHA256SUMS under
`~/checkpoint_backups/MLenvironment/walker_reward_v24_weak_teacher_continuation/`.

### 2026-12-24 — v24: result (addendum)

**Course gate refuted; v24 not adopted. v23 stays the base.** All 30 outputs
ran at 43faf25 from the clean worktree and passed the scorer's provenance,
episode-seed and layout checks. 400 episodes per policy, seed and condition.

**Primary, boxes cleared on the 3 cm course (v24 − v23).**

| Seed | v23 | v24 | Difference [95%] | Win |
|---|---|---|---|---|
| 21 | 2.73 | 3.01 | +0.28 [−0.04, +0.62] | no |
| 22 | 5.79 | 6.02 | +0.24 [−0.26, +0.73] | no |
| 23 | 3.56 | 3.86 | +0.29 [−0.11, +0.70] | no |
| 24 | 1.02 | 1.14 | +0.12 [−0.09, +0.32] | no |
| 25 | 1.65 | 2.01 | +0.36 [+0.12, +0.60] | yes |
| Pooled | 2.95 | 3.21 | +0.26 [+0.11, +0.41] | |

One seed wins and none loses. One win is refuted under the registered rule.
The pooled difference is also under the +0.3 floor. By block it is +0.37
[+0.15, +0.60] and +0.15 [−0.09, +0.37].

"Refuted" here means the gain is too small and too uneven to change the base.
It does not mean no gain: all five seeds point up and the pooled interval is
above 0. The second 5M steps bought about a fifth of what the first did on
the same episodes (v23 − v18: +1.25 [+1.12, +1.38]).

**Retention: every check passes.** Fall differences in points, both blocks:

| Condition | v24 − v23 | v24 − v18 | v23 − v18 |
|---|---|---|---|
| flat | −0.4 [−0.8, 0.0] | −1.7 [−2.3, −1.1] | −1.3 [−2.0, −0.6] |
| uneven | −1.5 [−2.4, −0.4] | −4.2 [−5.4, −3.0] | −2.7 [−4.1, −1.5] |
| push_180 | −0.7 [−1.8, +0.4] | −5.0 [−6.4, −3.7] | −4.3 [−5.7, −3.0] |
| push_strong | −3.6 [−6.0, −1.2] | −11.9 [−14.4, −9.5] | −8.3 [−10.9, −5.8] |
| push_timing | −2.4 [−3.7, −1.2] | −6.1 [−7.6, −4.6] | −3.7 [−5.3, −2.1] |
| forced lift | −2.5 [−3.7, −1.4] | −7.2 [−8.7, −5.7] | −4.7 [−6.3, −3.1] |
| course falls | −1.6 [−3.4, +0.2] | −8.2 [−9.7, −6.8] | −6.6 [−8.1, −5.2] |

Flat passes in 5/5 seeds. No seed clearly regressed anywhere. The largest
single-seed rise is seed 22 on push_180 (10 → 19 falls of 400).

v24 falls less than v23 on push_strong, push_timing, uneven and forced lift.
The registered rules only tested these for harm, so the gains are reported
comparisons, not findings. They need their own pre-registered replication
before they are cited or used to argue for v24. push_strong's per-block
interval crosses 0 in the 14M block (−2.6 [−5.9, +0.8]).

**Per box.** First-box clearance barely moved: v24 clears it in
1,642 of 1,996 arrivals (82%), v23 in 1,615 of 1,990 (81%). Mean course
displacement is 5.27 m, against 4.96 m for v23 and 3.48 m for v18. 234 of
2,000 v24 episodes reach the time limit, against 202 for v23.

**Priors.** Course gate refuted (~25%): happened. All push retention (~60%)
and all other retention (~70%): passed. Adopted (~30%): no. Final KL above
v23's in ≥ 3/5 seeds (~65%): yes, 4/5. Moving further from v18 did not cost
push recovery here.

**What follows, as registered.** This mix has plateaued by v23 for the course.
The next change is the training mix or the box height, not more steps. No
seeds or episodes are added to v24. Evidence is in
`docs/experiments/v24_weak_teacher_continuation/` (`scores.json`).

## Phase 3 robustness benchmark

The [fixed evaluation protocol](experiments/phase3_robustness/README.md)
started with the v18 checkpoint trained on seed 21. Across evaluation seeds
31001–31008 it passed the walking screen on flat and lateral-push terrain
(8/8 each) and on six uneven episodes. All eight randomized 2.5 cm obstacle
courses ended in falls, at a mean of 162 steps. Zero actions and synchronized
joint pulses passed none of the flat episodes.

All eight push rollouts survived the recovery window and cleared the forward
speed threshold at the first possible sample. This refuted the expectation
that forward recovery time would distinguish v18's responses at 180 N.
The added same-seed flat comparison measured 9.7 cm median peak lateral
offset. A repeat baseline run matched every shared episode metric exactly.
These are evaluation results for one trained checkpoint. The
[per-episode report](experiments/phase3_robustness/v18_seed21.json) records
the checkpoint and normalizer hashes for later comparisons.

### Five-seed v18, v23, and v24 comparison

The [five-seed report](experiments/phase3_robustness/five_seed/README.md)
reran protocol 1 for every checkpoint from training seeds 21–25 and
evaluation seeds 31001–31008. All 15 checkpoint and normalizer hashes matched
the registered manifest, and all three families resolved to the same
evaluation environment.

V24 passed 15 of 40 obstacle episodes, up from 6 for v23 and 4 for v18.
Its mean obstacle distance exceeded v23 in all five matched training seeds,
but seeds 24 and 25 still passed none of the obstacle episodes. Uneven passes
were 31, 37, and 38 of 40 for v18, v23, and v24.

The hypothesis that v24 would reduce median lateral offset in at least four
of five matched training seeds without losing push survivors was refuted.
Survival and forward recovery tied in all 120 push episodes, while v24
reduced median lateral offset in three training seeds and increased it
in two. A future push protocol needs a condition with room to distinguish
forward recovery. A separate obstacle difficulty ladder could measure
progress on the two training seeds that remain below the pass threshold.

### Stronger push and obstacle ladder

[Protocol 2](experiments/phase3_robustness/followup/README.md) ran all
15 checkpoints on the 15, 20, 25, 30, and 40 mm obstacle ladder and at 450 N,
alongside flat, 180 N and 25 mm reference cases. All 360 reference checkpoint
episodes reproduced protocol 1 exactly.

The obstacle hypothesis held. V24 exceeded v23 in mean forward distance
across the ladder for all five matched training seeds, against a four-seed
threshold. Walking-screen passes across the five heights were 41/200 for v18,
62/200 for v23, and 76/200 for v24. V23 had more passes at 20 mm, while
no checkpoint passed at 40 mm. The 15 mm case exposed progress in v24
seeds 24 and 25, which passed 7/8 and 6/8 at that height.

The stronger-push hypothesis was refuted. At 450 N, the earliest forward
recovery count fell by two, one, and four for v18, v23, and v24, below the
five-episode threshold for any family. All 120 eventually reached the
speed criterion, but only 19 v18, 16 v23, and 18 v24 episodes survived the
full recovery window. Keep survival as the primary measure for 450 N and
forward recovery as a separate diagnostic. The reports retain lateral
offsets and which windows were complete for paired comparisons.

## 2026-12-25 — v25: half the workers on obstacles, taken from uneven ground (pre-registration)

**Question.** v24's extra 5M steps under v23's mix cleared +0.26 boxes, below
the +0.3 floor. Does moving workers from uneven ground to the obstacle course
over the same 5M steps clear more, without losing uneven or push robustness?

**Disclosure.** Designed after seeing every v24 result and the Phase 3 ladder.
This is the second attempt to improve on v23.

**Design.** One new arm, seeds 21–25, experiment name
`walker_reward_v25_obstacle_half`. It is v24 with one change:

| | Push | Uneven | Repeated 3 cm boxes |
|---|---|---|---|
| v22, v23, v24 workers | 8 | 8 | 8 |
| v25 workers | 8 | 4 | 12 |
| v25 transitions per seed | 1,667,072 | 833,536 | 2,500,608 |

Everything else is v24's: start from the seed-matched v23 final model and
normalizer, 5M requested steps (5,001,216 actual), v18 as push teacher with one
Adam step per rollout on push workers only, and the same reward, PPO settings
and terrain specs. Only the final checkpoint is a candidate. It starts from
v23, not v24, because v23 is the base and v24 then serves as the matched
comparison: same start, steps and teacher, different mix. `src/` is unchanged
since v24 trained at 43faf25, and training must confirm that it still is.

**Why this change.**

- Push workers stay at 8. v19 thinned push exposure and lost push recovery,
  and changing the count would also change the teacher's data.
- Uneven has the most room: v23 fell in 1.0–3.8% of uneven episodes on four
  seeds (seed 24: 11.5%) in v24's evaluation, and v24 fell 1.5 points less.
- Box height stays at 3 cm. Seeds 24 and 25 clear only about 45–80% of the
  boxes they reach (first six boxes, v23 and v24), so taller boxes are premature. Lower or mixed
  heights are a separate change, and would confound this one.

**Evidence against it.** Going from 6 to 8 obstacle workers under the
full-strength teacher (v21 to v22) changed nothing measurable. v24 also added
1.67M obstacle transitions to v23 for only +0.26 boxes. If exposure is not the
limit, v25 will look like v24.

**Evaluation.** Policies v23, v24 and v25, all from one commit with clean
`src/` and `scripts/`. Conditions and protocol are v24's. Two fresh blocks,
`15_000_000 + 1000 * seed` and `16_000_000 + 1000 * seed`, with **400**
stochastic episodes per policy, seed, condition and block (800 in total;
v24 used 400). v18 is dropped: v23 has now been compared with it on several
blocks, and retention is judged against v23.

The doubling is for power. Simulated from v24's per-seed spread, and treating
that spread as fixed, a true gain of 0.4 boxes in every seed passes the gate
80% of the time at 400 episodes and 96% at 800. A gain equal to v24's observed
one passes about 20% of the time at either size.

**Decision rules.** Intervals are 95% from 2,000 paired bootstrap draws within
seed (RNG seed 0), over both blocks together.

- **Primary: course gate, v25 − v23 in boxes cleared.** Unchanged from v24. A
  seed wins when its interval is entirely above 0 and loses when entirely
  below 0.
  - *Holds:* at least 3/5 seeds win, no seed loses, the pooled difference is
    at least +0.3 boxes, and it is above 0 in each block separately.
  - *Refuted:* 0–1 seeds win, or the pooled difference is ≤ 0. Checked first.
  - *Inconclusive:* anything else.
- **Mix credit, v25 − v24 in boxes cleared.** Credited if the pooled interval
  is entirely above 0 and at least 4/5 seeds have a positive difference.
  Otherwise a course gain is not attributed to the mix. This does not affect
  adoption.
- **Retention, against v23.** Unchanged from v24. For push_180, push_strong,
  push_timing, uneven, forced lift and course falls, the upper end of the
  pooled paired fall difference must be at most +5 points, and no seed's v25
  Wilson interval may lie entirely above v23's. For flat, at least 4/5 seeds
  must have falls within +10 points and displacement at least 90% of v23's,
  both in the same seed.
- **Adoption.** v25 replaces v23 only if the course gate holds and every
  retention check passes.

**Reported, not scored.** v25 − v24 and v24 − v23 on every condition; every
pooled difference per block; per-box reach and clearance; displacement; push
transitions, pulses and final teacher KL. The v24 − v23 fall differences are a
fresh look at v24's unregistered push, uneven and lift gains. They stay
reported comparisons and cannot lead to v24 being adopted.

**Confounds, stated in advance.**

- Two exposures change together. A result is about the trade (4 uneven workers
  for 4 obstacle workers), not about obstacle exposure alone.
- v24 is one training run per seed. Mix credit covers episode noise, not how
  much a rerun of either arm would vary.
- PPO shuffles all workers into shared minibatches, so the push share is held
  but the gradient mix around it is not.
- The worker index sets each reset stream, so v25's obstacle workers do not
  all see the same course sequence as v24's.

**Priors, stated before any v25 checkpoint exists:**

| Prediction | Prior |
|---|---|
| Course gate holds | ~35% |
| Course gate refuted | ~30% |
| Mix credited over v24 | ~30% |
| All three push retention checks pass | ~80% |
| Uneven retention passes | ~70% |
| Forced lift, course falls and flat retention all pass | ~80% |
| v25 adopted | ~25% |

**What follows each outcome.** *Adopted and credited:* v25 becomes the base.
*Adopted, not credited:* v25 becomes the base, and the gain is put down to
training steps or run variation. *Gate holds but uneven retention fails:* v23
stays, and the next question is how to add obstacle workers without cutting
uneven. *Refuted:* obstacle exposure is not the limit at this teacher strength,
and the next change is box height variety or the teacher, not worker counts.
*Inconclusive:* v23 stays, with no seeds or episodes added to rescue v25.

**Next.** Build the config, launcher, evaluator and scorer with tests and a
smoke run, then freeze them in one commit and record it here. No v25 training
starts before that. Nothing has been built or trained yet.

**Tools frozen, 2026-12-25, at `d7a1cd8`.** `scripts/walker_train_v25.py`,
`walker_v25_evaluation.py`, `walker_v25_score.py` and
`walker_reward_v25_obstacle_half.yaml`, with 24 tests. The config differs from
v24's only in the experiment name and worker counts. The launcher refuses to
start if `src/` (other than that config) or the teacher callback differs from
43faf25. v25 uses v24's evaluation and rule functions, so v24's evaluator and
scorer gained optional arguments; rescoring v24 reproduces its committed
`scores.json` byte for byte. Smoke checks passed: two real training rollouts
with 24 workers on seed 21 (4,096 push transitions, teacher KL 2.27), and two
off-block episodes per condition for all three policies with matching course
layouts. No registered v25 run has started.

### 2026-12-29 — v25: training complete (addendum)

All five seeds trained at d7a1cd8 (the frozen tools). Each ran from 35,008,512
to 40,009,728 steps in one run with 813 teacher updates. Weights and
normalizers are finite, and the v23 and v24 checkpoints match v24's manifest.
Nothing has been evaluated.

| Seed | Teacher KL, last | Teacher KL, mean of last 20 | v24, mean of last 20 | v23, mean of last 20 | Push transitions | Push pulses |
|---|---|---|---|---|---|---|
| 21 | 2.67 | 2.86 | 2.48 | 2.40 | 1,667,072 | 12,466 |
| 22 | 3.35 | 2.90 | 3.26 | 2.81 | 1,667,072 | 12,476 |
| 23 | 2.64 | 2.76 | 2.96 | 2.41 | 1,667,072 | 12,479 |
| 24 | 3.31 | 3.48 | 3.40 | 2.63 | 1,667,072 | 12,482 |
| 25 | 2.89 | 2.87 | 2.82 | 2.25 | 1,667,072 | 12,491 |

As with v24, every seed sits further from v18 than v23 did over the last 20
updates. Against v24 the direction is mixed: three seeds higher, two lower.
This does not say whether behaviour improved or regressed.

**Interruption.** The memory-pressure watchdog stopped the first launch of seed
21 about 20 seconds in, before any checkpoint was saved, and seed 21 restarted
from v23. All seeds ran from a clean detached worktree of d7a1cd8. Details are
in `docs/experiments/v25_obstacle_half/training_launch.txt`.

The evaluation manifest is `checkpoints.json` in the same directory (sha256
4707802e…). Final models are backed up with SHA256SUMS under
`~/checkpoint_backups/MLenvironment/walker_reward_v25_obstacle_half/`.

### 2026-12-29 — v25: result (addendum)

**Course gate holds and every retention check passes: v25 is adopted and
replaces v23 as the training base. The mix is not credited.** All 30 outputs
ran at d7a1cd8 from the clean worktree and passed the scorer's provenance,
episode-seed and layout checks. 800 episodes per policy, seed and condition.
A separate count of cleared boxes from the raw episodes matches the scorer's
mean for each policy.

**Primary, boxes cleared on the 3 cm course (v25 − v23).**

| Seed | v23 | v24 | v25 | v25 − v23 [95%] | Win |
|---|---|---|---|---|---|
| 21 | 2.91 | 3.24 | 2.99 | +0.09 [−0.18, +0.35] | no |
| 22 | 5.80 | 5.96 | 6.67 | +0.88 [+0.54, +1.21] | yes |
| 23 | 3.26 | 3.99 | 3.60 | +0.34 [+0.05, +0.62] | yes |
| 24 | 1.10 | 0.98 | 1.18 | +0.09 [−0.07, +0.23] | no |
| 25 | 1.45 | 1.90 | 1.83 | +0.38 [+0.21, +0.54] | yes |
| Pooled | 2.90 | 3.21 | 3.25 | +0.35 [+0.24, +0.46] | |

Three seeds win and none loses. By block: +0.37 [+0.22, +0.52] and +0.34
[+0.18, +0.49]. The margin is thin: exactly the required three wins, seed 23's
lower bound is +0.05, and the pooled gain is just over the +0.3 floor.

**Mix credit, v25 − v24: no.** Pooled +0.04 [−0.07, +0.15], with 2/5 seeds
positive (22 and 24). Seeds differ in both directions: +0.71 [+0.35, +1.05] in
seed 22, −0.39 [−0.66, −0.08] in seed 23. As registered, the gain is put down
to training steps or run variation, not to the extra obstacle workers.

**v24 would also have met this gate on these episodes.** v24 − v23 is +0.31
[+0.20, +0.42], and +0.26 and +0.36 by block, with seeds 21, 23 and 25
entirely above 0 and none entirely below. This is a post hoc look and cannot
lead to v24 being adopted, but it matters for reading the result. On v24's own
evaluation, with half the episodes, the gap was +0.26 with one win. v25
passing where v24 failed is therefore not evidence that v25 is better.

**Fall differences** (points, both blocks):

| Condition | v25 − v23 (scored) | v25 − v24 | v24 − v23 |
|---|---|---|---|
| flat | +0.4 [−0.0, +0.8] | +0.3 [−0.1, +0.7] | +0.1 [−0.3, +0.4] |
| uneven | −0.5 [−1.2, +0.3] | −0.4 [−1.2, +0.4] | −0.1 [−0.8, +0.7] |
| push_180 | +0.2 [−0.7, +1.1] | +1.4 [+0.5, +2.3] | −1.2 [−2.0, −0.4] |
| push_strong | −2.2 [−4.0, −0.5] | +1.7 [+0.2, +3.5] | −3.9 [−5.6, −2.2] |
| push_timing | −0.6 [−1.6, +0.4] | +1.2 [+0.4, +2.2] | −1.8 [−2.8, −0.9] |
| forced lift | −0.7 [−1.5, +0.1] | +0.5 [−0.2, +1.2] | −1.2 [−2.0, −0.4] |
| course falls | −3.5 [−4.6, −2.2] | −1.4 [−2.6, −0.1] | −2.1 [−3.3, −0.9] |

Flat passes in 5/5 seeds and no seed clearly regressed against v23. Halving the
uneven workers did not measurably hurt uneven ground. v25 falls slightly more
than v24 under all three pushes, but the difference is clear only in the 16M
block. v24's push and lift gains over v23 appear again on fresh episodes; its
uneven gain does not. Only the v25 − v23 column was scored.

**Per box.** First-box clearance is about the same, 80–81%, for all three
policies. Mean course displacement is 4.92 m (v23), 5.28 m (v24) and 5.34 m
(v25), and 396, 479 and 535 of 4,000 episodes reach the time limit. v25 still
falls in 87% of course episodes, and seed 24 clears about one box.

**Priors.** Gate holds (~35%): happened. Mix credited (~30%): no. Push
retention (~80%), uneven (~70%), other retention (~80%): all passed. Adopted
(~25%): yes.

**What follows, as registered.** v25 becomes the base for training. Extra
obstacle workers have now shown no measurable benefit twice (v21 to v22, and
v24 to v25), so the next change should be something else. This adoption is
separate from the Phase 4 promotion gates below: v25 has not been run on them,
and v23 remains their incumbent. Evidence is in
`docs/experiments/v25_obstacle_half/` (`scores.json`).

## Phase 4 checkpoint promotion gates

The [version 1 gates](experiments/phase4_promotion/README.md) use v23 as
the incumbent. Obstacle promotion requires greater mean distance in at
least four matched training seeds and retention of the incumbent's pooled
ladder passes. The 450 N gate requires at least four of eight recovery-window
survivors in every training seed and no loss of survivors against the
incumbent in any seed.

On the archived Phase 3 panel, v24 cleared the obstacle gate with five of
five distance wins and 76 of 200 passes against v23's 62. It missed the
450 N floor in seeds 21–23 and lost one survivor against v23 in seed 25.
V18 passed neither gate. V23 also missed the push floor in seeds 21–23.
No checkpoint family qualified for promotion, so v23 remains the incumbent.
The [gate report](experiments/phase4_promotion/gate_report.json) preserves
all per-seed decisions and source report hashes. This application used
previously observed episodes. A future promotion should use a fresh reserved
evaluation seed panel with the frozen thresholds.

### 2026-12-29 — v25 on a fresh panel: not promoted

[Registered before the runs](experiments/phase4_promotion/v25_2026-12-29/README.md)
on evaluation seeds 32001–32008, with v23 as incumbent and v24 reported only.
**v25 fails both gates and v23 stays the incumbent.** v25 travels farther than
v23 in 2/5 training seeds (four needed), with 72 ladder passes against 67. At
450 N it has 19/40 survivors against 22/40, misses the floor in seeds 22 and
23, and loses survivors to v23 in seeds 22, 24 and 25.

The ~65% prior on the obstacle gate was wrong: v25's gain on the 3 cm course
did not carry over to this ladder. The two tests differ in action sampling,
box heights, spacing and episode count, and which one matters was not tested.
v24 passes the obstacle gate again (4/5 wins, 80 passes) but fails the push
gate. v25 stays the training base under its own registered rule. Together
with the lack of mix credit, this weakens the case that v25 is a better
walker than v24.

## 2026-12-30 — v26: stronger pushes for four workers (pre-registration)

**Question.** No family has passed the Phase 4 push gate at 450 N, and training
has only used 180 N pushes. Does training four workers on 375 N pushes raise
450 N survival, without losing the obstacle course or other skills?

**Disclosure.** Designed after seeing every v25 result, both Phase 4 panels and
the pilot below. 450 N is the known failure, so this targets a measured gate.
450 N itself stays out of training.

**Pilot (exploratory, existing v25 checkpoints, no training).** One push after
400 steps, 16 deterministic episodes per seed and force. Survivors of the
60-step recovery window:

| Seed | 300 N | 375 N | 450 N (Phase 4 panel, 8 episodes) |
|---|---|---|---|
| 21 | 15/16 | 10/16 | 5/8 |
| 22 | 9/16 | 4/16 | 1/8 |
| 23 | 12/16 | 6/16 | 1/8 |
| 24 | 16/16 | 11/16 | 5/8 |
| 25 | 15/16 | 9/16 | 7/8 |
| All | 67/80 | 40/80 | 19/40 |

On the training schedule (a push every 120 steps) at 450 N, all 40 stochastic
episodes fell, after 143–307 steps on average by seed. A wider pilot with more
forces and families was stopped by a time limit while other jobs held the CPU.
It saved no results. Rows and script: `docs/experiments/v26_strong_push/pilot/`.

**Why 375 N.** v25 survives it about half the time, so both outcomes are common
and there is something to learn. At 300 N three seeds have almost nothing left
to gain. Training at 450 N would put the gate's own condition in training.

**Design.** Two new arms, seeds 21–25, both resumed from the seed-matched v25
final model and normalizer for 5M requested steps (5,001,216 actual):

| Workers | v25 | v26 | v26 control |
|---|---|---|---|
| 180 N push, v18 teacher | 8 | 8 | 8 |
| Push, no teacher | – | 4 at **375 N** | 4 at 180 N |
| Uneven | 4 | 4 | 4 |
| Repeated 3 cm boxes | 12 | 8 | 8 |

Names are `walker_reward_v26_strong_push` and
`walker_reward_v26_strong_push_control`. The arms differ only in that force.
The new pushes keep the 180 N schedule (start step 60, every 120 steps, 0.1 s).
Each four-worker group is 833,536 transitions per seed. Teacher strength,
reward, PPO settings and the other terrain specs are v25's. Only final
checkpoints count, and the control cannot be adopted.

- The teacher does not act on the 375 N workers. v18 was trained at 180 N, so
  matching it there could hold the student to a policy that falls.
- The four workers come from obstacles. Extra obstacle workers showed no
  measurable benefit twice, and 8 is v24's count.
- The control exists because v24 and v25 could not separate a mix change from
  5M more steps without a matched arm.

**Evaluation.** Policies v25, v26 control and v26, all from one commit with
clean `src/` and `scripts/`.

- *450 N survival:* the Phase 3 `push_strong` case unchanged (flat, one 450 N
  push after 400 steps, deterministic), 200 episodes per policy and seed on
  evaluation seeds 40001–40200. An episode that falls before the push counts as
  not surviving, as in the Phase 4 gate.
- *Everything else:* v25's conditions and protocol on two fresh blocks,
  `17_000_000 + 1000 * seed` and `18_000_000 + 1000 * seed`, 400 stochastic
  episodes per policy, seed, condition and block.

**Decision rules.** Intervals are 95% from 2,000 paired bootstrap draws within
seed (RNG seed 0).

- **Primary: 450 N survival, v26 − v25.** A seed wins when its interval is
  entirely above 0 and loses when entirely below 0.
  - *Refuted:* 0–1 seeds win, or the pooled difference is ≤ 0. Checked first.
  - *Holds:* at least 3/5 seeds win, none loses, and the pooled difference is
    at least +15 points.
  - *Inconclusive:* anything else.
- **Force credit: 450 N survival, v26 − control.** Credited if the pooled
  interval is entirely above 0 and at least 4/5 seeds are positive. Otherwise a
  gain is not attributed to the force. This does not affect adoption.
- **Retention, against v25.** v25's checks unchanged: for push_180,
  push_strong (240 N), push_timing, uneven, forced lift and course falls, the
  pooled paired fall difference has an upper end of at most +5 points and no
  seed's Wilson interval lies entirely above v25's. For flat, at least 4/5
  seeds have falls within +10 points and displacement at least 90% of v25's.
- **Course retention, new.** Boxes cleared on the 3 cm course, v26 − v25: the
  lower end of the pooled interval must be at least −0.3 boxes. Course falls
  alone would miss a loss, because v25 already falls in 87% of those episodes.
- **Adoption.** v26 replaces v25 as the training base only if the primary holds
  and every retention check passes.

**Power.** Simulated with v25's panel survival per seed as the baseline and
survival capped at 97%, a true +20 points in every seed passes the primary 98%
of the time, +15 passes 44% and +10 about 1%. This counts episode noise only,
not run-to-run training variation.

**Phase 4 promotion is separate.** If v26 is adopted, it is run once against
v23 on a fresh panel, evaluation seeds 33001–33008, under the version 1 gates.
That gate is hard to pass on eight episodes: with v23 at its two-panel survival
rates, a policy surviving 80% in every seed passes the push gate about 31% of
the time, and 90% about 62%. A failed gate would not undo adoption.

**Confounds, stated in advance.**

- v26 − v25 changes force, push share, obstacle share and steps together. Only
  v26 − control isolates force.
- Each arm is one training run per seed. Credit covers episode noise, not how
  much a rerun would vary.
- Workers at 375 N fall more, so they hold more early-episode data.
- PPO shares minibatches across workers, so 375 N gradients can affect every
  skill.
- The robot has no hip roll, which may limit lateral recovery. Seeds 24 and 25
  often survive 450 N already, so the limit is not absolute.

**Priors, stated before any v26 checkpoint exists:**

| Prediction | Prior |
|---|---|
| Primary holds | ~45% |
| Primary refuted | ~30% |
| Force credited over control | ~60% |
| 180 N, 240 N and timing retention all pass | ~85% |
| Course falls and boxes-cleared retention pass | ~60% |
| Uneven, forced lift and flat retention all pass | ~75% |
| v26 adopted | ~25% |
| v26 passes both Phase 4 gates, if adopted | ~10% |

**What follows each outcome.** *Adopted and credited:* v26 becomes the base and
goes to the Phase 4 panel. *Adopted, not credited:* the same, with the gain put
down to push share, steps or run variation. *Primary holds but retention
fails:* v25 stays, and the next question is protecting the lost skill.
*Refuted:* push force in training is not the limit at this exposure, and the
next look is at the falls themselves, including the missing hip roll.
*Inconclusive:* v25 stays, with no seeds or episodes added.

**Next.** Build the two configs, launcher, evaluator and scorer with tests and
a smoke run, then freeze them in one commit. The teacher callback must accept
the fourth worker group. No v26 training starts before that. Nothing has been
built or trained yet.

**Tools frozen, 2026-12-30, at `cfcd711`.** No full v26 run exists yet. The
launcher is `scripts/walker_train_v26.py --arm strong|control`, the evaluator
`scripts/walker_v26_evaluation.py` (`--survival` for the 450 N primary,
`--block` for the rest) and the scorer `scripts/walker_v26_score.py`. The rules
are those registered above. Checks before freezing:

- Both arms completed a two-rollout smoke run on seed 21, and each evaluation
  mode a two-episode smoke run off the registered seeds.
- On Phase 4's seeds 32001–32008, the 450 N evaluator reproduced the recorded
  v25 seed 21 rows exactly.
- The v24 scorer and v25 launcher gained parameters whose defaults keep their
  old behaviour; re-scoring v24 and v25 gave byte-identical results.
- The teacher's per-worker check sees the terrain name, not the force, so a
  test checks that the workers are built with 180 N and 375 N (or 180 N).

### 2026-12-31 — v26: result (addendum)

**The primary is inconclusive and two retention checks fail: v26 is not adopted
and v25 stays the training base. The push force is credited.** All ten runs
trained at 373df73 from 40,009,728 to 45,010,944 steps, with finite weights. All
45 evaluation outputs ran at fe03159 (same `src/` and `scripts/` as the frozen
tools) and passed the scorer's provenance and seed checks. A separate count
from the raw episodes matches the survivor, fall and boxes-cleared totals.

**Primary, 450 N survivors of 200 (differences in points).**

| Seed | v25 | control | v26 | v26 − v25 [95%] | Win | v26 − control [95%] |
|---|---|---|---|---|---|---|
| 21 | 55 | 46 | 62 | +3.5 [−4.0, +10.5] | no | +8.0 [+1.0, +15.0] |
| 22 | 44 | 33 | 52 | +4.0 [−3.0, +11.0] | no | +9.5 [+2.0, +16.5] |
| 23 | 2 | 3 | 14 | +6.0 [+2.5, +9.5] | yes | +5.5 [+1.5, +9.5] |
| 24 | 81 | 71 | 75 | −3.0 [−10.0, +3.5] | no | +2.0 [−5.5, +9.0] |
| 25 | 93 | 101 | 106 | +6.5 [+2.0, +11.0] | yes | +2.5 [−2.0, +6.5] |
| Pooled | 27.5% | 25.4% | 30.9% | +3.4 [+0.7, +6.3] | | +5.5 [+2.9, +8.2] |

Two seeds win and none loses, so the rule gives inconclusive, not refuted. The
size is not in doubt, though: the upper bound of +6.3 is far below the +15
floor. Seed 23 still survives only 7% of 450 N pushes.

**Force credit: yes.** The pooled interval is above 0 and all five seeds are
positive. Part of the gap is the control sitting below v25 (−2.1 [−4.7, +0.6],
not clear of 0), so the credited +5.5 is not the gain over v25.

**Fall differences** (points, both blocks; only v26 − v25 was scored):

| Condition | v26 − v25 | v26 − control | control − v25 | Check |
|---|---|---|---|---|
| flat | −0.5 [−0.9, −0.1] | −0.3 [−0.6, +0.1] | −0.2 [−0.6, +0.2] | pass (5/5) |
| uneven | −0.9 [−1.5, −0.2] | −0.8 [−1.5, −0.1] | −0.1 [−0.8, +0.7] | pass |
| push_180 | −0.5 [−1.4, +0.4] | +0.1 [−0.7, +0.9] | −0.6 [−1.4, +0.2] | pass |
| push_strong (240 N) | −2.6 [−4.3, −0.9] | −2.3 [−4.0, −0.6] | −0.3 [−2.0, +1.5] | pass |
| push_timing | −0.3 [−1.3, +0.6] | −0.2 [−1.2, +0.8] | −0.1 [−1.1, +0.8] | **fail**, seed 22 |
| forced lift | −1.1 [−1.9, −0.4] | −0.2 [−0.9, +0.5] | −0.9 [−1.7, −0.1] | pass |
| course falls | +2.0 [+0.7, +3.3] | +0.9 [−0.4, +2.2] | +1.2 [−0.0, +2.4] | **fail**, seed 22 |

Boxes cleared: 3.27 (v25), 3.19 (control), 3.11 (v26). v26 − v25 is −0.16
[−0.27, −0.05], inside the −0.3 limit, so that check passes.

**Both failures are seed 22.** Every pooled fall limit is met. Seed 22's Wilson
intervals sit entirely above v25's: push timing 98 falls of 800 against 54, and
course falls 492 against 415. The control did not clearly regress there (61
and 452). With one run per arm and seed, this cannot separate the push force
from run variation. Neither failure affects the primary, so v26 would not have
been adopted without them.

**Priors.** Primary holds (~45%): no; refuted (~30%): no. Force credited
(~60%): yes. All push retention (~85%): failed, on push timing. Course retention
(~60%): failed. Uneven, lift and flat (~75%): passed. Adopted (~25%): no. The
45% on the primary was too high: the pilot showed v25 surviving about half of
375 N pushes, but training on them moved 450 N survival very little.

**What follows, as registered.** v25 stays, with no seeds or episodes added. No
Phase 4 panel was run, since it was conditional on adoption. Four workers at
375 N give a real but small effect, and this result does not say whether more
exposure, more force or the missing hip roll is the limit. Evidence is in
`docs/experiments/v26_strong_push/` (`scores.json`; manifest sha256 5ced1d0c…).
Final models of both arms are backed up with SHA256SUMS under
`~/checkpoint_backups/MLenvironment/`.

## 2026-12-31 — Why v25 and v26 fall at 450 N (diagnostic, exploratory)

No training. The question from the v26 result: is the limit too little
strong-push training, too little force, or the missing hip roll? These episodes
had already been scored, so nothing here is a registered test.

**Method.** `diagnostic.py` replays the first 100 of the registered 450 N
episodes per seed for v25 and v26 (999 usable; one fell before the push) and
changes one thing at the push. `phase.py` then repeats 450 N pushes at nine
start steps (401 to 433, every 4) in both directions, 20 episodes per seed, and
runs the policy reflected left-to-right (10 episodes per seed). Replays match
the registered survival outcome in every usable episode.

**Findings**

1. **The registered 450 N case tests one moment of the gait.** The gait clock
   starts at zero and the push always comes at step 401, so it always lands at
   phase ~0.5, in right stance or flight. There, pushes toward −y are survived
   53.7% of the time and pushes toward +y 2.7% (pooled v25 and v26). The
   headline score is mostly the −y half.
2. **Direction and timing both matter.** Over all nine timings, −y against +y
   is 36% against 16% for v25 and 40% against 19% for v26. Pooled survival for
   +y ranges from 2.5% to 37.5% with timing.
3. **The left-right gap is learned, not physical.** The body is mirror
   symmetric. Reflecting the whole policy swaps the sides: v25 goes from
   +y 16 / −y 36 to +y 34 / −y 16, and v26 from 19 / 40 to 39 / 19. The clearest
   case is v26 seed 25, which survives 93% of −y pushes and 16% of +y pushes;
   reflected, it survives 91% of +y and 15% of −y. This body, without hip roll,
   can therefore survive 450 N from either side.
4. **Training exposure does not explain the gap.** Training pushes choose
   either side with equal probability, and their schedule (every 120 steps
   against an 18.6-step cycle) spreads over the gait cycle. Why each policy
   settles on a strong side is unknown.
5. **Recovery skill differs by seed.** At the push, handing the same state to
   seed 25's network lifts seed 23 from 1% to 50% (v25) and from 4% to 55%
   (v26). Seed 23's network drops every other seed to 2–18%. Seed 23's weakness
   is mainly in its response, not in the state it is pushed in.
6. **What survivors do.** Within a policy and seed, survivors step their foot
   outward in the push direction: 0.16 m against 0.04 m for fallers 0.4 s after
   the push (AUC 0.90). Every fall is toward the push. This is a description of
   survival, not a proven cause.
7. **Survival falls steeply with force.** At the registered timing, +y survival
   is 96 / 69 / 26 / 2.7% at 225 / 300 / 375 / 450 N; −y is
   99.6 / 97 / 84 / 54%.

**Ruled out or weakened**

- *Missing hip roll as the limit at 450 N:* refuted for the sampled timings by
  finding 3. Hip roll might still help; it is not required.
- *A rigid-tipping limit near 340–350 N* (my estimate before the runs): refuted
  by the same result. Stepping makes the estimate inapplicable.
- *Nothing could save the +y falls:* at the registered timing only 26% of +y
  episodes are survived by the policy, by any of 8 noisy draws or by any other
  seed's network, against 98.5% for −y. That first looked like a body limit.
  It reflects that all ten policies share the weak side at that moment.

**What reflection cannot do.** Switching to the reflected policy only when the
push lands is weaker than reflecting the whole episode: v26 seed 25 reaches 60%
on its weak side, not 91%, and seeds 22 and 23 gain little. It is not a
deployable fix. Seeds 22 and 23 are weak on both sides (at most 17%), so
symmetry alone would not repair them.

**Limits.** Ten policies from five seeds, and v26 descends from v25. Reflected
runs start the gait clock half a cycle off and lose 2.7% of episodes before the
push. A planned zero-action standing control was dropped: the body falls
without a push.

**Recommendation for v27 (not registered).** Train for left-right symmetry,
for example by adding reflected samples to each PPO update, before trying more
force or a hip-roll joint. It changes neither the body nor checkpoint
compatibility. Score both push directions over several gait phases, because the
step-401 case hides most of the weakness. Evidence and scripts are in
`docs/experiments/v26_450N_fall_diagnostic_2026-12-31/`.

## Training policy options

The training-pipeline check for Prompt 6a reproduced ignored
`training.policy_kwargs` on fresh PPO, SAC, and TD3 models. The runner now
passes those options to Stable-Baselines3 and validates the mapping,
activation name, and conflicts with the existing training shorthands.

A CPU smoke run used `robot_walk_basic` with seed 21, one environment, and
64 training steps through the CLI. Reloading the saved PPO checkpoint
confirmed the YAML's ELU activation, actor layers `[16, 8]`, and value
layers `[12, 8]`. This checks configuration and checkpoint round-tripping.
