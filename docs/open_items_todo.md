# Development Roadmap

Last updated: 2026-11-18

This is the active roadmap. Historical review findings have been folded into
the completed summary below so completed work is not presented as pending.
The append-only
[`walker_learning_history.md`](walker_learning_history.md) is the canonical
teaching narrative and decision ledger for walker experiments; new studies
must record both successful changes and failed hypotheses there.

## Priority 1: Runtime And GUI Performance

- All tracked Priority 1 items are complete (see Completed Foundations).

## Priority 2: Evaluation And Operations

- All tracked Priority 2 items are complete (see Completed Foundations).

## Priority 3: Learning Quality And Features

- (2026-08-06) **v11 uneven continuation: the trained terrain improved a lot,
  nothing transferred, and flat regressed. Gate passes fell 3/12 → 2/12.**
  Seed-matched 5M continuation from each v9 checkpoint, single intervention
  `terrain.preset: flat → uneven` at the 2.5 cm the suite evaluates.

  | terrain | steps v9→v11 | falls v9→v11 | disp v9→v11 | |
  |---|---:|---:|---:|---|
  | flat | 785→**712** | 3%→**22%** | 13.72→13.76 | worse |
  | uneven | 174→**410** | 98%→**65%** | 1.79→**6.62** | much better |
  | obstacles | 116→113 | 100%→100% | 1.63→1.62 | unchanged |
  | push recovery | 451→**390** | 100%→100% | 7.29→**6.78** | worse |

  Uneven survival more than doubled and displacement nearly quadrupled — a large
  real gain from one iteration — but 65% falls is still far outside the 30% gate,
  so it is 0/3 before and after and **the gate cannot see the progress**.
  Obstacles showed literally zero transfer (both versions fall at ~step 112,
  where the first 10 cm obstacle arrives). Flat regressed via catastrophic
  forgetting: every seed got leapier (flight 12.4%→20.9%, 13.7%→20.7%,
  21.9%→27.7%) and seed 23 lost its flat pass.
- (2026-08-06) **DO NOT continue the sequential-stage approach to obstacles.** It
  would repeat the pattern — obstacles improve, uneven and flat decay — ending
  with a policy good at nothing. Staged continuation is right when stages
  *compose* (balance → velocity → gait each built on the last) and wrong when
  they *compete*, which terrain types do: the gait that handles undulation is not
  the most stable gait on flat.
- (2026-08-06, RESOLVED 2026-08-13) **Mixed-terrain training — implemented.**
  `terrain.mix` samples a full terrain spec per `reset()` from the env's seeded
  RNG (commit `ffbb988`). Rebuilds only the static terrain boxes, so the
  once-per-env `_build_world()` optimisation survives (+0.23 ms/reset, ~0.04% of
  an episode). Episode terrain is reported in `info["terrain_preset"]`.
- (2026-08-13) **v12 mixed terrain: the hypothesis is refuted. Gate passes
  3/12 — identical to v9, all on flat.** Three seeds, 10M continuation from the
  matched v9 checkpoints, all four evaluated terrains in the mix.

  | terrain | steps v9→v12 | falls v9→v12 | disp v9→v12 | |
  |---|---:|---:|---:|---|
  | flat | 785→737 | 3%→**13%** | 13.72→14.50 | worse |
  | uneven | 174→**274** | 98%→**87%** | 1.79→**4.08** | better, below v11's 410 |
  | obstacles | 116→119 | 100%→100% | 1.63→1.61 | unchanged |
  | push recovery | 451→455 | 100%→100% | 7.29→8.12 | wash |

  v11's regression was blamed on flat *leaving* the distribution. In v12 flat
  was a quarter of every batch and **still** regressed (3%→13%). The competition
  between terrains is intrinsic to sharing one set of weights, not an artifact
  of the schedule. Mixing recovered the flat gate pass v11 lost and added
  nothing new.
- (2026-08-13) **Always read this experiment family at three seeds.** v12 flat
  falls were (5%, 20%, 15%) and uneven steps (287, 348, 187). Seed 21 alone
  reads as a clean fix; the three-seed read is a refutation.
- (2026-08-13, SUPERSEDED same day by the obstacle ladder below — the claim
  was too broad) **Obstacles is unlearnable with the v2 observation.** Nine checkpoints across v9/v11/v12, three
  configs, two training distributions, one of which trained on obstacles
  directly for ~2.5M steps: displacement 1.58–1.65 m and 100% falls in every
  cell, with 1.62 ± 0.05 m over twenty episodes (every episode dies in the same
  place). `_build_terrain` places 10 cm boxes spanning y ∈ [−0.55, 0.55] — not
  steppable around; measured foot clearance is 23.7 mm — not steppable over;
  and the v2 observation has **no exteroception**, so the policy cannot perceive
  one before striking it. The only reachable strategy, lifting every foot above
  10 cm on every terrain, is charged against by the flight and torque penalties.
  Fix is a capability change: a terrain height sample ahead of the stance foot
  (checkpoint-incompatible, like `include_previous_action`), or an obstacle
  height a blind gait can clear. Until then it consumes a quarter of every
  mixed-terrain budget for a constant.
- (2026-08-13) **Obstacle ladder: the cliff is at 2–3 cm, and the transfer
  suite could not see progress.** Six checkpoints (v9, v12 × seeds 21–23),
  seven heights, 20 episodes each, no training budget. Every policy traverses
  1 cm obstacles (10–45% falls) and half-clears 2 cm; everything saturates from
  4 cm up at ~115 steps / 100% falls. So obstacles are unlearnable *above about
  the policy's own foot clearance*, not unlearnable outright.

  v12 improved 3 cm survival 176→266 steps (+51%) while its 10 cm number moved
  116→119. The suite probed obstacles at 10 cm only — deep in the saturated
  floor — so **v11's and v12's "zero transfer to obstacles" were partly
  instrument artifacts.** FIXED: the suite now also probes 2 cm and 3 cm, 10 cm
  retained for series continuity, guarded by a test.
- (2026-08-13) **Exteroception is demoted as the next capability change.**
  Seeing a 10 cm wall does not help a foot that lifts 2.2 cm, and the policy
  already clears obstacles it cannot see when they are within its swing height.
  The binding constraint is swing height — reward/actuation, not observation —
  and far cheaper to test than a checkpoint-incompatible obs change.
- (2026-11-18, v13 Step 0) **Break-even premise refuted; v13 not run.** Only 0.3–7% of the extra swing steps that come with higher lift are flight, so +10 mm costs ≤0.18 reward against ~2.5 gained. The min() finding stands, but something other than airtime caps the binding leg at ~18–25 mm. Per-component follow-up (same day, ledger): **no reward term charges for lift**. Higher-lift swings earn +1.4 to +2.6 total reward per 10 mm (5/5 seeds), so reward economics are not the cap and there is no mechanism left for paying more for clearance (v13 or a higher weight). The result is observational (state confounding is possible). Forced-lift intervention (same day, ledger): **lift is costly, (a) 3/5**. Swing-phase flexion offsets raise clearance by only +1.5 to +4.6 mm while falls climb to 80–95%, and the observational gain was state confounding. **Clearance-reward line closed:** no v13 and no weight change. More lift has to be learned together with balance (curriculum, own pre-registration) or come via exteroception. Open decision: is push recovery (49–75% falls, also balance under perturbation) the next target?
- (2026-11-20) **Single-push screening complete** (ledger; durable raw records in `docs/experiments/push_diagnostic_2026-11-20/`): 4,800 exactly paired replays, five seeds. At 180 N, lateral excess falls exceed sagittal by ≥10 points in 3/5 seeds (registered hypothesis holds); forward pushes also show a deficit in 3/5. No 180 N fall occurs within 0.5 s; conditional medians ~1–1.3 s. Double support is at least as vulnerable as flight in this exploratory sample. The follow-up used the separately registered v14 Step 0 (see below). Earlier claims that forced lift uniquely established balance as the clearance cap, or uniquely proved state confounding, were too strong; see the screening protocol's interpretation boundary.
- (2026-11-20) **Owner chose push recovery as the next target. v14 pre-registered** (ledger): push-recovery continuation from v9 (`walker_reward_v14_push_continuation`, v11 with the push spec as terrain, 5M steps, seeds 21–25). Step 0 complete (see below). Training and evaluation complete (see below), scored on: 180 N push falls (primary), held-out 240 N and 90-step-schedule pushes, flat retention, forced-lift falls at dose 0.4. Assumes lateral push recovery is in scope (no hip roll); withdraw v14 if the owner rules that out.
- (2026-11-27) **v14 Step 0 complete: delayed/cumulative** (ledger). 140/312 falls in complete push cycles arrived within one second (44.9%, 95% CI 39.3–50.5%). World-axis tilt at termination agreed with the last push in 87.9% of post-push falls, versus 28.4% by body-roll sign. This measures lag and orientation, without separating delayed single-push effects from accumulation. v14 training is pending.
- (2026-11-27) **v14 scored: adopt as the new walker base** (ledger). H-push 5/5, H-general 5/5 on both held-out pushes, H-cost holds; H-balance refuted (0/5; seed 25 worse under forced lift). Flat return −3 to −14% (unscored). NEXT: owner picks the next target; the registered follow-up branches (randomised schedule, obstacle curriculum on v14) were not triggered.
- (2026-11-27) **v14 flat return drop decomposed** (ledger; `docs/experiments/v14_flat_reward_2026-11-27/`). Consistent contributors (≥4/5 seeds): velocity 41% of the drop (more clipping in 5/5, less distance in 4/5), flight 15%, orientation 5%, action rate 4%, action 2%, touchdown rate 1%; phase contact (18%) is seed 21 alone. v14's flat gait is more vigorous: actions up 10–23%, flight fraction up in 5/5. Observational. Velocity share superseded by the next item.
- (2026-11-27) **v14 flat velocity split: no extra clip loss at 1 m/s; v9 return-scoring artefact found** (ledger; `docs/experiments/v14_flat_velocity_2026-11-27/`). Backward motion is negligible (≤0.014 m per episode), and v14 overspeeds *less* than v9 in 4/5 seeds. The earlier "more clipping" was v9 being scored at its 0.15 m/s ramp-start target. Corrected flat return gap is 0.6–12%, significant in 3/5; 38% of it is consistent charges (flight, orientation, action rate, action, touchdown rate). Evaluation tooling fixed the same day (next item).
- (2026-11-27) **Fixed: evaluation scores ramped configs at the ramp's end target** (ledger). New `TaskSpec.evaluation_env_config` hook; walker sets `target_velocity` to `velocity_target_ramp.end`. It covers CLI `eval`/`multi-seed`, best-model eval, `walker_diagnostics`, fall-telemetry render and `render-replay`. Rollouts are unchanged; pre-fix returns for v2–v10 and `walker_low_velocity_candidate` are not comparable with post-fix ones.
- (2026-11-28) **Ramp-end rescore done** (ledger, 2026-11-27 and 2026-11-28; `docs/experiments/ramp_end_rescore_2026-11-27/`). v9's registered returns were re-scored at 1 m/s: every v14 − v9 delta moves 30–85 toward v14, and no verdict changes. v2–v8 have no checkpoints. v10 and low-velocity were retrained from scratch (seeds 21–25) and added to the table. v10 is indistinguishable from v9 and loses to v14 under every push condition in 5/5 seeds. Low-velocity falls in 35% of flat episodes. No standing changes.
- (2026-11-28) **Slower-gait explanation of low-velocity's push survival: refuted** (ledger, pre-registration and result; `docs/experiments/gait_speed_2026-11-28/`). Low-vel is 3–10% slower than v9, v10 and v14 in every seed. But within a policy, slower pushes do not survive better: r < 0 in only 2/5 seeds for v9 and for v10. Matching on pre-push velocity leaves its advantage over v10 at 2.7 points [0.9, 4.5]. It steps at 6.2–6.9 Hz with 0.14–0.16 m steps, against 3.7–4.5 Hz and 0.23–0.30 m. Cadence as a push-robustness mechanism is untested; pre-register it before pursuing.
- (2026-11-28) **Cadence explanation of low-velocity's push survival: inconclusive** (ledger, pre-registration and result; `docs/experiments/gait_speed_2026-11-28/cadence_summary.json`). Within a policy, faster-stepping episodes survive pushes slightly more often. Pooled r is 0.074 [0.024, 0.125] for low-vel, 0.046 [−0.022, 0.118] for v9 and 0.033 [−0.021, 0.088] for v10, all positive in 4/5 seeds. Pre-push velocity does not explain it. v14 is flat (r 0.006) and survives best at v9's cadence. **Candidate (pre-register first):** a cadence-shaping arm (touchdown-rate target) continued from v9 or v14, evaluated on push_180.
- (2026-11-30) **v16 cadence-shaping continuation: inconclusive; v14 retained** (ledger, 2026-11-29 pre-registration and 2026-11-30 result; `docs/experiments/v16_cadence_2026-11-29/`). Gate passed: flat cadence was 6.32–6.43 Hz in 5/5 seeds. Primary: 3/5 Wilson wins. push_180 falls went 26/27/21/29/28 → 1/13/11/8/0, and the pooled paired difference is −19.6 points [−24.0, −15.2]. Retention passed in 5/5: flat falls were lower and displacement was 8–14% higher. On uneven terrain and the forced-lift probe, results were mixed; seed 25 regressed to 91 and 95 falls. **Next (pre-register first):** an unchanged-v14 5M continuation from the same frozen checkpoints, scored against v16 under the primary rule, to separate cadence from extra push training. Optionally, an independent repeat of the primary on fresh episode seeds.
- (2026-11-30) **v16 attribution control: cadence credited** (ledger, pre-registration and result; `docs/experiments/v16_control_2026-11-30/`). The control is v14 continued 5M steps unchanged; its flat cadence stayed at 3.80–4.15 Hz. On push_180, v16 − control is −16.6 points [−21.0, −12.6], with v16 lower in 5/5 seeds and leave-one-seed-out D between −12.0 and −18.8. Control − v14 is −3.0 [−8.2, +2.0], with large run-to-run variance; seed 23 went 21 → 46. Seed 25's uneven-terrain and forced-lift regressions under v16 (91 and 95 falls) are absent in its control (31 and 15).
- (2026-11-30) **v16 adoption test on fresh episode seeds: not adopted, v14 retained** (ledger; `docs/experiments/v16_adoption_2026-11-30/`). On push_180, v16 − v14 = −21.4 points [−24.6, −18.4], with 5/5 seeds; flat retention passes. Uneven retention fails because of seed 25 (91 → 192 of 200). Forced-lift retention fails pooled (+15.6 [+12.2, +18.9]) and in seeds 21 and 25. v17 (v16 plus a 50/50 push_180/uneven mix) was pre-registered, trained and scored (ledger, 2026-12-01).
- (2026-12-01) **v17 terrain-robust cadence continuation: not adopted, v14 retained** (ledger; `docs/experiments/v17_terrain_cadence_2026-12-01/`). Gate passes (6.4 Hz, 5/5). Primary holds: push_180 v17 − v14 = −23.0 points [−26.3, −19.7], 5/5 seeds; push gain kept against v16 (+1.7 [−0.4, +3.8]). Flat and uneven retention pass (seed 25 uneven 190 → 9). Forced lift fails: +20.1 [+16.4, +23.8], seeds 21, 22, 25 regressed. v18 (swing-leg perturbation) was pre-registered (ledger, 2026-12-02).
- (2026-12-02) **v18 swing-perturbation continuation of v17: pre-registered and trained** (ledger). New env option `environment.swing_perturbation` adds the forced-lift probe's pulse to training (25% of raw lift-offs, dose 0.2–0.6, 8 steps); every evaluation env drops it. Config `walker_reward_v18_swing_perturbation_continuation`, evaluator entry `v18`, scorer `scripts/walker_v18_score.py`; episode seeds 4,000,000 + 1000·s. Training finished 2026-12-05 04:39Z (exit 0); scored below.
- (2026-12-05) **v18 adopted, replacing v14** (ledger; `docs/experiments/v18_swing_perturbation_2026-12-04/`). Gate 5/5; push_180 v18 − v14 −22.3 [−25.4, −19.2], 5/5 seeds; flat, uneven (−40.0) and forced lift (−18.5 [−21.7, −15.3]) retention pass; against v17, push and uneven kept and forced lift −38.8. Forced lift is in-distribution. **Next:** the held-out swing-perturbation probe below.
- (2026-12-05) **Held-out swing-perturbation probe of v18: pre-registered** (ledger). Five held-out probes on flat (`dose_0.7`, `late`, `reverse` 0.2, `stance`, `hip_only`) plus `none` and `trained`, v14/v17/v18, 200 episodes per seed from block 5,000,000+1000·s; primary is v18 − v17 pooled over held-out probes. Tooling: `scripts/walker_swing_probe.py`, `scripts/walker_swing_probe_score.py`. Ran and scored (see below).
- (2026-12-05) **Held-out swing probe scored: H-swing-general holds** (ledger; `docs/experiments/v18_swing_probe_2026-12-05/`). Valid (`trained` v18 − v17 −34.5); held-out v18 − v17 −17.1 [−18.5, −15.6], 5/5 seeds; generalises to all five probes. Weakness flag: `reverse` v18 − v14 +8.8 [+5.4, +12.3]. Against v14 no net held-out gain (+0.4). **Next (registered):** a walker arm targeting obstacles (3 cm and 10 cm fail for every policy); pre-register it on v18.
- (2026-12-05) **v19 obstacle continuation from v18 pre-registered** (ledger). Add fixed 2.5 cm boxes to v18's terrain mix at equal weight with 180 N pushes and 2.5 cm uneven terrain. Evaluate 3 cm passage with one second of recovery, repeated 3 cm falls, and flat, push, uneven and forced-lift retention.
  Evaluator and scorer frozen at 2b88597 (ledger addendum, with priors). **Done 2026-12-06: primary inconclusive (3/5), not adopted** — box passage up, push and forced-lift retention failed (`docs/experiments/v19_obstacle_continuation_2026-12-05/`).
- (2026-12-06) **v20 obstacle continuation with push exposure protected, pre-registered** (ledger). v19's mix with push restored to half of episodes (push 2 : uneven 1 : obstacles 1), from v18, seeds 21–25, 5M steps. Same decision rules as v19 against v18; v19 run on the same episodes as a reported comparison. Pairing check replaced by proximity (bitwise match before the robot first comes within 0.02 m of the box), with v19's observed/fail/succeed treatment fixed in advance. Next: train, then freeze the evaluator and scorer before testing on block `8_000_000 + 1000 * seed`.
  Evaluator and scorer frozen at 39f2a18; trained 2026-12-10. **Scored 2026-12-13, recorded 2026-12-14: primary holds (4/5), not adopted.** Repeated 3 cm course 1/5, and push and uneven retention failed (seed 25 regressed throughout). Box success matched v19's (72.9%) with less push regression than v19 (`docs/experiments/v20_obstacle_push_protected_2026-12-06/`).
- (2026-12-14) **v22 push teacher with obstacles at a third of workers, pre-registered** (ledger). v21's matched control/teacher design from v18 with workers 8 push / 8 uneven / 8 repeated 3 cm boxes (v21 used 12/6/6), seeds 21–25, 5M steps, `scripts/walker_train_v22.py`. Candidate: teacher arm. Primary: repeated 3 cm course falls below v18 in ≥3/5 seeds, plus v21's retention rules. Evaluator and scorer frozen at 53d853d (block `10_000_000 + 1000 * seed`; policies v18, v22 control, v22 teacher, v21 teacher). Trained and scored 2026-12-15: **refuted**. Teacher 0/5 course wins, with all retention checks passing; control 2/5 course wins but failed push retention. v18 stays adopted (ledger, 2026-12-15).
- (2026-12-15) **v23 quarter-strength push teacher, pre-registered** (ledger). v22's config and starting checkpoints, `PushTeacher` with 1 update per rollout (v22: 4), seeds 21–25, `scripts/walker_train_v23.py`. v22 control and teacher reused as dose-series comparisons. Primary: repeated 3 cm course falls below v18 in ≥3/5 seeds, plus v22's retention rules; block `11_000_000 + 1000 * seed`. Evaluator and scorer frozen at 678af16 (evidence directory `docs/experiments/v23_weak_teacher/`). Training launched 2026-12-16 (provenance in `docs/experiments/v23_weak_teacher/training_launch.txt`). Result 2026-12-20: gate holds (3/5), retention passes, adopted by the registered rule. Dose series written up; v23 adopted as the walker base (checkpoints backed up). Replication of the unregistered push_strong gain pre-registered 2026-12-20 (ledger). Evaluator and scorer frozen at 596d5f5. Result 2026-12-22: **holds** at −5.4 points [−7.95, −2.75], 4/5 seeds, about half the original −11.0 (`docs/experiments/v23_push_strong_replication/`).
- (2026-12-22) **v24 second 5M-step continuation, pre-registered** (ledger). From v23, same settings, teacher still v18, seeds 21–25. Primary: boxes cleared on the repeated 3 cm course vs v23 (≥3/5 seeds win, none loses, pooled ≥ +0.3, positive in both blocks), plus retention vs v23; blocks `13_000_000` and `14_000_000 + 1000 * seed`, 200 episodes each. Launcher, evaluator and scorer frozen at 9862ce6. Trained 2026-12-24 (final models backed up). **Result (2026-12-24): course gate refuted (1/5 seeds, +0.26 boxes), all retention passed, not adopted; v23 stays.**
- (2026-12-25) **v25 obstacle-heavy mix, pre-registered** (ledger). v24's design with workers 8 push / 4 uneven / 12 repeated 3 cm boxes, from v23, teacher v18, seeds 21–25. Primary: boxes cleared vs v23 (v24's gate); mix credit vs v24; blocks `15_000_000` and `16_000_000 + 1000 * seed`, 400 episodes each. Tools frozen at `d7a1cd8`. Trained 2026-12-29 (final models backed up). **Result (2026-12-29): course gate holds (3/5 seeds, +0.35 boxes), all retention passed, adopted as the training base; mix not credited (+0.04 vs v24).** Failed both Phase 4 promotion gates on a fresh panel (2026-12-29); v23 stays the incumbent there.
- (2026-12-30) **v26 stronger pushes, pre-registered** (ledger). From v25, workers 8 push 180 N with teacher / 4 push 375 N without / 4 uneven / 8 repeated 3 cm boxes, and a control with those 4 at 180 N; seeds 21–25, 5M steps each. Primary: 450 N survival vs v25 (≥3/5 seeds win, none loses, pooled ≥ +15 points) on evaluation seeds 40001–40200; force credit vs the control; retention on blocks `17_000_000` and `18_000_000 + 1000 * seed`. Tools frozen at `cfcd711`, all ten runs trained at `373df73` (final models backed up). **Result (2026-12-31): primary inconclusive (2/5 seeds, +3.4 points), force credited (+5.5 vs control), push-timing and course retention failed in seed 22, not adopted; v25 stays the base.** No seeds or episodes added.
- (2026-12-31) **450 N fall diagnostic done (exploratory, ledger).** Falls are mostly a learned left-right imbalance: reflecting a policy swaps its strong and weak side (v26 seed 25: 93% / 16% becomes 15% / 91%), so the body can survive 450 N without hip roll. The registered 450 N case pushes at one gait phase only. **Next (owner decision):** pre-register v27 as left-right symmetric training from v25, scored in both directions over several gait phases. Seeds 22 and 23 are weak on both sides and may need more than symmetry.
- (2026-11-27) **v14 first-obstacle diagnostic complete.** 500 exactly matched triplets. Passage plus 60-step survival was 491/500 on flat, 343/500 at 2 cm, and 194/500 at 3 cm. The registered 3 cm hypothesis holds: 201/297 adverse pairs fell before crossing after loaded front-face foot contact. Another 79 fell after crossing within 60 steps. Shin colliders were disabled by the v14 config. **Next:** the ledger pre-registers v15, a 2.5 cm obstacle continuation from the five v14 checkpoints, with 3 cm passage and flat/push retention gates.
- (2026-11-18, ANSWERED — see ledger; break-even half refuted by Step 0 above) The 5 cm target is out of reach: the reward is min(left,right) (weaker leg binds, 4–6 mm discarded) and the binding leg's marginal gain is ~break-even with its airtime cost. COM-vs-sole is not the cause (1.8 mm). Candidate: mean/per-leg term, pre-registered first.
- (2026-08-13, answered above) **NEXT, and it is telemetry before training: why is
  `bilateral_clearance_target: 0.05` not reached?** The reward has asked for
  5 cm of clearance at weight 8.0 since v9; the policy delivers 21–26 mm, under
  half. Determine whether the term saturates, is outcompeted by the flight and
  torque penalties, or measures a height other than the one that matters for
  obstacle traversal — before spending a run on raising its weight.
- (2026-08-13) **Do not model obstacle traversal as a single clearance
  threshold.** Clearance coincides with the cliff at population level but does
  not rank seeds: v9 s23 has more clearance (25.6 mm) and worse obstacle
  performance (90% falls at 2 cm) than v9 s21 (20.9 mm, 50%). A blind policy
  cannot phase-align its swing, so arrival timing is luck.

- (2026-08-02) **NEXT TARGET: terrain, not reward.** v9 is a three-seed,
  visually-approved flat-terrain result at 13/13 on gate v4. The transfer suite
  measured a hard 0/3 baseline on uneven, obstacles and push recovery. All three
  policies trained flat-only with no curriculum, so this is zero-shot transfer
  and the failure is expected rather than a defect. Train the same config with
  the existing terrain curriculum and re-run the suite; that is a direct test of
  the stated objective with a measured baseline to beat.
- (2026-08-02) **Transfer suite, 20 stochastic episodes per terrain per seed:**

  | terrain | passing | steps | falls | displacement |
  |---|---|---:|---:|---:|
  | flat | **3/3** | 754–800 | 0–10% | 12.90–14.29 m |
  | uneven (2.5 cm) | 0/3 | 170–178 | 95–100% | 1.70–1.95 m |
  | obstacles (10 cm) | 0/3 | 111–122 | 100% | 1.62–1.65 m |
  | push recovery (180 N) | 0/3 | 404–486 | 100% | 6.65–7.82 m |

  Push recovery is the closest gap: per-push recovery is **98.2–100%** and
  episodes cover 6.6–7.8 m, but every episode eventually falls. The policy
  absorbs individual pushes and cannot keep doing so indefinitely.
- (2026-08-02) **Visual review PASSED for all three seeds.** Flat rollouts run
  the full 800 steps for 13.97–14.19 m, peak torso height 0.683–0.693 (limit
  1.0). A cropped filmstrip over one gait cycle shows legs scissoring in clear
  alternation, knees flexing, feet lifting clear, torso upright, arms
  counter-swinging. None of the tracked exploits is present. Rendered with
  imageio/PIL, not `RecordVideo` — MoviePy is not in the lockfile and a
  dependency change was not warranted for a review artifact. Artifacts in
  `outputs/walker_reward_v9_flight_cost/visual_review/`.
- (2026-08-02) **Gate v4: the slip criterion now reads
  `gait_mid_stance_contact_point_slip_speed_mean`; `max_slip_speed` stays 0.18.**
  Owner decision, on the grounds that the whole-phase metric was not providing
  the feedback it was introduced for — it exists to catch a foot sliding under
  load, and 10–41% of its value was a landing transient that is not sliding and
  scales with speed. Against the corrected metric 0.18 is a *stricter* sliding
  test. **Audit required by the 2026-07-28 precedent was run:** exactly one
  checkpoint crosses to the passing side (v9 seed 23, the intended one). v10
  still fails and also fails clearance, so slip was never its deciding
  criterion; v7corr and v8 pass under either metric. **All three v9 seeds now
  pass gate v4 at 13/13 on flat.**

- (2026-08-02) **OBJECTIVE RESTATED: the goal is a framework that demonstrably
  improves a locomotion policy over iterations. Running is acceptable and
  preferred over walking.** Everything below dated 2026-07-29 to 2026-08-02 that
  chases the 10% double-support floor and 10% flight ceiling was pursuing
  *walking specifically*, which is no longer the target. Read those entries as
  history, not as open work.
- (2026-08-02) **Gate v3 supersedes v2.** `min_double_support_fraction` is
  REMOVED (running has none by definition, so any floor forbids the preferred
  gait); `max_flight_fraction` returns to **0.60** (its pre-v2 value, derived
  from open-loop commanded gaits measuring 17–56%); and
  `max_contact_duty_imbalance: 0.15` is ADDED to do the anti-degenerate work the
  support criteria were doing implicitly — it excludes the 2026-07-28 asymmetric
  bound (0.289) directly rather than using flight as a proxy for asymmetry.
  0.15 means one leg carries 57.5% of stance; healthy gaits measure ~0.02. All
  chatter, launch, standing and sliding guards are unchanged. This was a gate
  change made with a candidate in view, permitted only because the *objective*
  changed; no threshold was placed using v9's numbers.
- (2026-08-02) **v9 is a three-seed result: 2/3 pass gate v3, and all three
  learned to run.** Identical config, `--seed` only.

  | seed | steps | falls | disp | speed | clearance | slip | flight | gate v3 |
  |---:|---:|---:|---:|---:|---:|---:|---:|---|
  | 21 | 800 | 0% | 14.29 m | 1.07 m/s | 22.3 mm | 0.1534 | 12.4% | **13/13 PASS** |
  | 22 | 800 | 0% | 13.99 m | 1.05 m/s | 27.8 mm | 0.1570 | 13.7% | **13/13 PASS** |
  | 23 | 754 | 10% | 12.90 m | 1.03 m/s | 33.8 mm | 0.2178 | 21.9% | 12/13 fail: slip |

  Seed variation is a spread in style (seed 23 lifts higher and flies more), not
  the difference between locomotion and collapse. All three are symmetric
  (0.021–0.027 vs a 0.15 limit). First three-seed walker result where every seed
  produced real locomotion. **Seeds 21 and 22 are eligible for visual review and
  transfer evaluation.**
- (2026-08-02) **Seed 23 fails only on the slip threshold that is documented as
  uncalibrated, and it was NOT moved.** `max_slip_speed: 0.18` was frozen at a
  0.15 m/s target and is applied at 1.03 m/s to a metric that includes the
  landing transient. Seed 23: whole-phase 0.2178 (fails by 0.0378), mid-stance
  0.1283 (would pass with 0.0517 spare), transient share **41.1%** — the largest
  measured, and coherent with its higher-lifting, higher-flight gait. Neither the
  threshold nor the metric was changed: the 2026-07-28 precedent forbids swapping
  a corrected instrument into a live gate with a candidate in view, and seed 23
  is that candidate. **Open question to settle with no candidate in view:**
  switching the slip gate to `gait_mid_stance_contact_point_slip_speed_mean`
  while keeping 0.18 is arguable on physical grounds alone (the transient is not
  sliding, scales with speed, and varies 10–41% by gait), the same shape of
  argument as the 2026-07-28 link-origin → contact-point correction.

- (2026-08-02) **`walker_reward_v9_flight_cost` completed and is rejected at
  11/13.** The single intervention was `flight_penalty_weight: 0.5 → 1.0`, set
  at ~1.6x the 0.64 break-even weight computed from v8's reward economics. (A
  proposed "unscheduled flight penalty" was rejected before implementation as a
  duplicate: at `stance_duty: 0.6` the reference schedule expects a foot in
  stance at every phase — measured expected flight fraction exactly 0.0000 — so
  unscheduled flight *is* flight, already charged unconditionally.) Stochastic
  results: flight 22.04% → **12.39%**, but double support 11.59% → **8.88%**;
  both support criteria fail. Displacement 14.29 m, 0% falls, slip 0.153 m/s,
  stride 0.592 m, cadence 5.93 all pass. Deterministic scored 12/13 (flight
  9.77% clears; double support 9.33% is the only miss), but the gate evaluates
  stochastic. v8 and v9 now **bracket** the target: a scalar on either term
  moves both, because flight, single support and double support are three
  states summing to one. Seeds 22–23, transfer, and visual approval remain
  blocked.
- (2026-08-02) **`walker_reward_v10_stance_duty` completed and is rejected at
  10/13 — worse than v9, and the projection behind it was wrong.** The single
  intervention was `gait.stance_duty: 0.6 → 0.65`, taking nominal overlap 20% →
  30%. It projected 12.7% realized double support by assuming v9's 42.2% window
  occupancy was a policy property that would carry to a longer window. Measured
  occupancy was **22.4%**, and absolute in-window overlap *fell* (8.44% →
  6.73%). Double support reads exactly 0.1000 (a bare pass), but the scheduled
  share of it dropped 95.0% → 67.3%, so on the targeted quantity — correctly
  scheduled overlap — v10 is strictly worse. Everything else regressed: flight
  27.38%, clearance 12.4 mm (fail), slip 0.327 m/s (fail), stride 0.396 m, falls
  20%, schedule match 0.704. **Mechanism: stance duty and swing time are one
  knob.** 65% stance leaves 0.193 s of swing; the bilateral clearance reward
  collapsed 0.143 → 0.058 and clearance halved, so single support fell 16.1
  points and that mass went to flight, not double support. Do not raise
  `stance_duty` further and do not rescue it with `cycle_period_s`.
- (2026-08-02) **STOP TUNING REWARDS FOR THE SUPPORT CRITERIA. Zero of 24
  existing checkpoints ever satisfied flight ≤10% and double support ≥10%
  together, and the two are positively coupled among converged policies**
  (r = +0.442 over all 24, +0.554 at ≥8M, **+0.636 over the 8 final
  checkpoints** — it strengthens with maturity, so it is not a training
  artifact). Reaching the gate needs the two moved in opposite directions,
  against that coupling. Repeat measurements of the same policy differ by only
  0.08–0.59pp (DS) and 0.16–0.97pp (flight), so between-run spread is real.
  Closest is **v9 at violation 0.0223** (DS 9.54%, flight 11.77%). Honest limit:
  8 mature policies from 4 related reward structures is not the space of all
  gaits, so this justifies stopping 28-minute reward runs, not declaring the
  problem impossible.
- (2026-08-02) **A landing-softness reward is NOT justified — the hypothesis was
  refuted by its own measurement.** Following the 2026-07-26 precedent (measure
  that the predictor predicts before proposing the reward), landing impact was
  tested against two outcomes with rank-based AUC, since interval length takes
  only three values and Pearson r is meaningless on it. Landing impact does not
  discriminate interval length: `land_vz` AUC 0.434, `combined_bw` 0.444,
  `lead_force` 0.483 — in the null band, with `land_vz` pointing the wrong way.
  What predicts a bounce is the *trailing* leg (`trail_force` 0.776,
  `trail_ankle_sat` 0.733), not the landing (`land_vz` 0.479): a bounce is
  failed unloading, not a hard landing. What predicts longer intervals is pelvis
  height (AUC 0.295, lower is longer) and horizontal foot speed (0.698).
- (2026-08-02) **Correction to the decomposition recorded earlier the same day.**
  `DS fraction = cadence × mean interval` is wrong: cadence (debounced
  alternating touchdowns) is not the double-support interval *rate*, and a raw
  touchdown count over-reports by ~3.5×. The identity that holds, verified to
  err 0.0000 on four checkpoints, is `DS fraction = DS interval rate × mean
  interval length`. Interval length does not shrink as rate rises (r = +0.222,
  n=4), so the rate lever survives its screen — but n=4 is a screen for a
  disqualifying negative, not a confirmation.
- (2026-08-02) **Double-support telemetry study completed (no training budget);
  it separates two defects that had been treated as one.** 791 DS intervals from
  the v9 checkpoint over 20 stochastic episodes. (1) **DS is a 1–3 control-step
  impact transient** — 48.3% last one step, 43.2% two, 8.5% three, **0% four or
  more**, against a scheduled overlap window of **6.6 steps**. The
  `phase_double_support_reward_weight` term has been paying for a state the gait
  cannot occupy by a factor of 4.4, which explains why v8 and v10 could not
  convert window length into realized overlap. (2) **The gate floor is nearly in
  reach**: `DS fraction = cadence × mean interval` = 5.931/100 × 1.497 = 8.88%,
  and the 10% floor needs 1.686 steps — **+0.19 steps, +12.6%**. The 6.6-step
  schedule and the 10% gate are different asks by 4.4×. (3) **The handover is an
  impact**: 2.14× body weight combined at onset (leading 1.38×, trailing 0.75×),
  19.8% of intervals end with the *leading* foot bouncing off, and trailing-ankle
  torque saturation is DS-specific (58.9% at cap in DS vs 21.2% in single
  support; hip is ~47% in both, so hip saturation is not informative).
  (4) Two headline correlations were duration artifacts and reverse per step:
  `target_delta` +0.633 → −0.272, `sat_max` +0.376 → **−0.567** (more
  saturation → shorter DS). **Conclusion: reward weights are exhausted; do not
  run another single-scalar variant on this structure.**
- (2026-08-02) **The no-retrain torque probe is inconclusive — do not cite it
  either way.** Running the unchanged v9 policy at raised caps made DS rarer and
  shorter (baseline 419 intervals / 9.02% DS → all×4 17 intervals / 3.32%), but
  the interval collapse shows the policy is off-distribution under changed
  dynamics. It cannot separate "torque is not the constraint" from "this policy
  cannot exploit extra torque"; the script pre-declared that a null result would
  be weak. A real actuation test requires **retraining** at a raised cap (~28
  min). Note the ankle's 100 N·m cap is sourced from `atlas_v3.urdf` effort
  values, so raising it is a **modelling change, not a tuning knob**, and must be
  argued as such.
- (2026-08-02) **Standing after v10: v9 is the best candidate at 11/13**,
  failing only double support (8.88%) and flight (12.39%). Three levers have now
  been tried against those two criteria — scheduled-overlap reward (v8), flight
  price (v9), window length (v10) — and each redistributed mass among flight,
  single and double support without reaching the corner where both pass. **No
  further single-scalar variant on this reward structure is justified without a
  new measured mechanism.** The next work should be a telemetry-only study (the
  2026-07-26 precedent, which rejected two reward candidates before training) of
  what actually terminates double support: measure, per cycle, the time between
  trailing-foot loading and trailing-foot liftoff, and what predicts an early
  liftoff. If nothing predicts it, the reward structure is not the constraint and
  the PD/actuation limits should be examined instead.
- (2026-08-02) **The v9 shortfall is window duration, not aiming — superseded in
  part by the v10 result above, which shows a longer window does not convert.** Phase telemetry:
  `reward_phase_contact_mean` 0.869 (86.9% schedule match) and
  `reward_phase_double_support_mean` 0.0422 at weight 0.5, i.e. 8.44% of steps
  are in-window *and* in double support — **95.0% of all the double support the
  policy produces is already correctly scheduled.** The policy fills only
  **42.2% of the 20% overlap window** `stance_duty: 0.6` provides and would need
  50% to clear the 10% floor. Raising the incentive to aim at a window it
  already hits is therefore the wrong lever; lengthening the window is the
  mechanism-matched one. At v9's observed 42% occupancy, `stance_duty: 0.65`
  projects ~12.7% realized double support and `0.7` ~16.9%. **Gate coupling that
  must be decided first:** gate v2's 10% double-support floor was *derived* as
  half the nominal overlap at duty 0.6; changing the duty breaks that derivation
  and turns 10% into an absolute threshold needing its own justification
  (human walking is ~20% double support at comfortable speed, so 10% remains
  conservative). Settle that as a gate-design question before running a duty
  candidate, not after.
- (2026-08-02) **Watch item: clearance is trending toward the chatter
  direction.** v8 34.5 mm → v9 22.3 mm, against a 20 mm floor. Part of how v9
  bought reduced airtime was lifting less. Cadence and stride are unharmed, so
  it is not chatter yet, but a successor pushing the flight penalty harder
  should be expected to fail clearance before it delivers support.
- (2026-08-02) **Slip-ceiling recalibration attempted; threshold deliberately
  unchanged.** The method that calibrated the clearance floor (an open-loop
  scripted gait) does not transfer: clearance is an actuator-capability measure
  that survives a falling rollout, while slip requires sustained balanced
  locomotion at speed, and the only policies that provide it are the candidates
  themselves — calibrating from those is what made gate v1 certify chatter. The
  measurement did find a real defect: the gate metric
  `gait_contact_point_slip_speed` fixed the rotation artifact but still averages
  the whole contact phase, so it carries the landing transient, which scales
  with locomotion speed and is gait-dependent (37% of v7's gated value, 10% of
  v8's). `gait_mid_stance_contact_point_slip_speed` is added as **telemetry
  only**, per the 2026-07-28 precedent; `max_slip_speed` stays 0.18 on the
  whole-phase metric. Both v7 and v8 pass on both metrics, so no past decision
  turned on it, but v8's margin is 6%. Revisit the gate only as a deliberate
  gate-design change, without a candidate in view.
- (2026-07-29) **Walker gait gate v2 is frozen and the corrected v7 rerun is
  rejected.** The gate uses
  `gait_contact_point_slip_speed_mean` with the unchanged 0.18 m/s ceiling,
  requires double support ≥10%, and tightens flight from ≤60% to ≤10%. The
  support limits were derived independently from the configured anti-phase
  reference: `stance_duty: 0.6` produces 20% nominal double support and no
  flight, so the gate retains half the nominal overlap and allows a symmetric
  10% raw-contact tolerance. The from-scratch seed-21 10M rerun proved the
  debounced bilateral-clearance signal works: stochastic clearance improved
  17.6→32.5 mm, true slip 0.163→0.124 m/s, flight 20.66→12.96%, falls 10→0%,
  and reward contribution 0.100→0.218 per step. It passed 10/12 criteria but
  missed double support (4.91% <10%) and flight (12.96% >10%), so no visual
  approval, seeds 22–23, or transfer is allowed. Any next candidate must target
  support occupancy explicitly while retaining gate v2 and the corrected
  bilateral signal; do not rerun v7 again for seed luck. The next isolated
  seed-21 candidate is `walker_reward_v8_support_overlap`: it adds a 0.5
  phase-gated double-support reward, paid only during the reference schedule's
  20% overlap, so standing and in-phase hopping cannot farm it. Its completed
  10M seed-21 evaluation clears the support floor (11.59%) and slip ceiling
  (0.170 m/s), but fails flight (22.04% >10%); reject it for promotion and do
  not run seeds 22–23 or transfer. Any successor must reduce flight without
  sacrificing the recovered scheduled overlap.
- The 2026-07-25 promotion-scale walker and arena matrices completed, but no
  candidate earned behavioral promotion. The report readiness fields are true
  because the seed and budget gates were satisfied; every walker diagnostic
  remained `untrained_equivalent`, and arena matches timed out almost
  universally. Detailed evidence is in
  [`learning_quality_studies.md`](learning_quality_studies.md).
- The stochastic-balance and low-velocity phases now pass their one-seed
  screens. Independent staged seeds 21–23 (100k balance + 200k low velocity)
  averaged 700 stochastic steps, 18.3% falls, and 0.93 m displacement. Only
  seed 22 produced clear forward locomotion (1.60 m), so locomotion remains
  seed-sensitive. The resumable `walker-velocity` matrix completed nine 150k
  continuations. `velocity_sigma_010` ranked first, but only seed 22 passed;
  stronger forward weighting was worse. The next walker work should target
  gait structure or phase coordination rather than more scalar velocity-reward
  pressure. Phase 1 of the
  [`walker gait-coordination plan`](plans/2026-07-26-walker-gait-coordination.md)
  is complete: contact/strike/slip telemetry established three-seed baselines,
  zero-default structural rewards and gait gates are tested, and the four
  variants completed seeds 21–23 × 150k. Slip-only came closest but seed 21
  exceeded the frozen 0.18 m/s slip ceiling; displacement remained only
  1.26–2.00 m across seeds. Renders of slip-only seeds 21 and 22 confirmed an
  upright compact alternating shuffle without an obvious exploit. A seed-21
  50k screen then rejected weight 0.75 on displacement (0.967 m) and weight
  1.0 on slip (0.18065 m/s). Do not advance either weight or loosen the slip
  threshold. The seed-21 50k velocity-ramp screen is rejected: retaining slip
  weight 0.5, the 0.15--0.25 m/s ramp gained only +0.097 m (0.200 m vs 0.104 m
  control), missed the 1 m and 30%-fall gates, and showed no longer stride or
  swing. Do not advance it to seeds 21--23 or add a sustained-swing touchdown
  reward without a new measured mechanism. New qualified-swing telemetry
  measures stride length, swing duration, clearance, and cadence to determine
  whether any gain is longer stepping rather than contact chatter. Keep
  PPO/SAC/TD3 comparisons deferred until the final 3 m transfer gate clears.
- (2026-07-26) The seed-21 50k sustained-swing touchdown screen is rejected.
  Calibration used 3,155 individual stochastic touchdown events from the
  fixed-target control (p75: 50 ms airborne duration, 0.5 mm clearance), then
  retained the 0.15 m/s target, 0.5 slip weight, and every frozen gate. The
  qualified-progress candidate reached 0.260 m versus 0.104 m control
  (+0.157 m), below the required +0.25 m; it also missed the 1 m displacement
  and 0.003 m alternating-touchdown-progress floors. Do not advance to seeds
  21--23, 300k, transfer, or algorithm comparisons.
- (2026-07-26) A telemetry-only seed-21 placement analysis rejects
  foot-placement shaping before training: 578 sustained touchdown pairs had
  a lead-to-next-touchdown-progress correlation of -0.054. Do not create a
  50k foot-placement reward candidate from this non-predictive signal.
- (2026-07-26) A telemetry-only seed-21 stance-phase analysis also rejects a
  reward candidate before training. Across 3,985 completed stances in 20
  episodes, stance advance correlated with displacement (r=0.705), but duration
  correlated negatively (r=-0.492) and slip positively (r=0.308). The required
  low-slip, longer-advance mechanism is not present; do not run a stance reward
  screen.
- (2026-07-26) **Gait gate corrected; it previously certified contact chatter.**
  The frozen "at least 15 alternating touchdowns per 100 steps" floor was
  calibrated from the chattering baseline. At 60 Hz control the rate is
  `3.33 × cycle_frequency_Hz`, so 17–20 per 100 steps is a 5–6 Hz cycle with
  10.9 mm strides and 0.7 mm clearance, and a genuine 1 Hz gait (~3.3 per 100
  steps) would have failed. None of the five prior rejections was decided by
  that floor — they turned on displacement, slip, fall rate, or correlation — but
  the gate never discriminated, and the ranking score's `+ cadence / 100` term
  actively favoured a faster shuffle. The gate is now a cadence band of 1.5–8.5
  plus stride (≥0.10 m), clearance (≥0.02 m), and progress (≥0.05 m) floors.
  Gate v2 supersedes its provisional support/slip terms as recorded above.
  Open-loop measurement showed the actuator lifts a foot 33.7 mm at the study's
  own settings versus the learned 0.7 mm, so control authority is not the
  bottleneck.
- (2026-07-26) **Budget is the other blocker.** Measured throughput is 5,970 fps,
  so the 50k rejection screens cost ~8 s and a three-seed 150k matrix ~75 s,
  while 10M steps costs 28 min. Re-baseline at 5–10M steps per seed before
  running further variant comparisons; deltas at 150k are seed noise. Remaining
  candidate levers, in order: alive-bonus/fall-penalty economics and target
  velocity have now been rebalanced in `walker_low_velocity_candidate`
  (`alive_bonus: 0.125`, `fall_penalty: 2.0`, and a 0.15→1.0 m/s ramp over 3M
  continuation steps). The staged candidate now also reopens exploration with
  `log_std_init: -1.0`, `ent_coef: 1e-3`, a 0.5 action scale, and `gamma:
  0.995`; evaluate the combined schedule before further reward changes.
- (2026-07-26) The seed-21 3M economics/natural-velocity screen completed.
  The 0.15→1.0 m/s ramp improved stochastic displacement from 1.97 m to
  7.70 m, but failed the frozen gait gate: fall rate was 40% (maximum 30%) and
  stance slip was 0.317 m/s (maximum 0.18 m/s). Do not promote the ramp; the
  speed increase needs a mechanism that controls slip and falls.
- (2026-07-26) Re-baseline before any further A/B work: run the single
  `walker_low_velocity_candidate` configuration for 10M steps each on seeds
  21, 22, and 23. Its native training path includes the 0.15→1.0 m/s
  three-million-step ramp; do not introduce another variant until it walks
  reliably across all three seeds.
- (2026-07-27) The three 10M runs completed. At the final 1.0 m/s target,
  deterministic displacement was 9.02–11.26 m and peak height remained below
  0.71 m, confirming real forward locomotion rather than a launch. But stance
  slip was 0.41–0.57 m/s (far above the 0.18 m/s gate) and seed 23's stochastic
  fall rate was 60%. Do not add a faster target. First evaluate slip/recovery
  mechanisms with a fixed baseline, one-seed 1M screens, then three-seed 3M
  confirmation only if every screen meets the existing fall/slip limits.
- (2026-07-27) The slip/recovery evaluation completed. Phase 0 recorded six
  falls across 15 stochastic renders: five recovery failures and one touchdown
  overshoot. The pooled p90 clip was 1.3398 m/s, so touchdown overshoot did not
  justify the conditional damping screen. Seed-21 1M slip weights 0.25 and 0.5
  reduced stochastic slip from 0.500 m/s to 0.348 and 0.290 m/s, but neither
  reached 0.18 m/s. Cadence remained 19–23 alternating touchdowns per 100 steps
  with 6.7–7.5 cm strides, and renders confirmed contact chatter. Do not run
  recovery-noise, Phase 2, transfer, or competing speed/algorithm variants from
  these checkpoints. The next proposal must target longer swing/stride and
  recovery state sensitivity without relaxing the frozen gates.
- (2026-07-27) Corrected the walker observation documentation: coordinate-free
  v2 has 35 values including two foot contacts, not the old position-based
  layout. Previous applied action is now available as an opt-in 10-D v2
  extension (45 values total); enable it only for a new training lineage.
- (2026-07-27) Implemented that new-lineage evaluation as
  `walker-action-memory`. It holds the bounded 0.5 slip intervention and all
  natural-speed/gait gates fixed while comparing matched seed-21 35-D control
  and 45-D previous-action policies from scratch. A 2,400-step smoke completed
  both arms but is deliberately ineligible for advancement. Run the full 10M
  screen; only a metrics-passing and visually approved candidate may proceed
  to seeds 22–23 and transfer.
- Run the feasible-combat arena candidates at a short one-seed budget. Advance
  to three seeds × 30k only when attack hits/damage are nonzero and timeout
  falls below 90%; the report now enforces those thresholds.

## Retained Limitations

- The GUI permits one active in-process training run.
- Shared-policy arena training remains single-process through SuperSuit; use
  self-play for native parallel arena rollouts.
- Observation changes are checkpoint-incompatible by design: walker v1/v2 and
  arena 8D/13D checkpoints must not be mixed.

## Completed Foundations

- (2026-07-31) Separated immutable registry execution identities from reusable
  sweep/morphology output variant IDs. Direct training now generates a fresh
  opaque registry key, GUI orchestration passes its pre-registered key
  explicitly, registry reads expose `variant_id`, and conflicting identity
  reuse fails instead of updating an unrelated run.
- (2026-07-31) Corrected morphology selection so all candidates train before a
  single final tournament under the original common environment config. Every
  compared Elo now comes from the same competitor field and evaluation
  protocol.
- (2026-07-26) Walker evaluation now fans episodes out across process-backed
  vector environments for the `eval` command, quality-study checkpoint
  diagnostics, and periodic best-model selection. `evaluation.workers` caps
  parallelism, auto mode never exceeds the episode count, and strided seed
  streams preserve deterministic, non-overlapping episode coverage.
- (2026-07-26) Established an append-only walker learning history that records
  hypotheses, controlled changes, per-seed evidence, visual checks, failures,
  decisions, and lessons. Future experiments have a standard entry template so
  the eventual successful process can be taught without losing rejected paths.
- (2026-07-26) Completed the gait-coordination 150k matrix and stronger
  stance-slip rejection screen. Slip-only was the closest three-seed variant,
  but not every seed passed. Five-rollout stochastic renders checked its
  strongest and slip-gate-failing seeds. Neither 0.75 nor 1.0 passed the fixed
  seed-21 screen, so no candidate advanced to 300k or transfer testing.
- (2026-07-26) Started the gait-coordination gate. Walker episodes now report
  support fractions, debounced touchdowns, valid alternation, progress per
  alternating strike, stance slip, same-foot sequences, and action deltas.
  Diagnostics and TensorBoard propagate the metrics. Zero-default alternating
  progress and stance-slip reward terms were calibrated from seeds 21–23 and
  completed a four-variant 24-worker smoke plus a 50k rejection screen without
  changing checkpoint shapes.
- (2026-07-26) Added a seed-matched velocity-reward continuation study. It
  resumes balance checkpoints, compares two tighter velocity sigmas plus a
  higher forward-weight candidate, and rejects aggregate-only successes by
  requiring every seed to pass the stochastic locomotion gate. The completed
  seeds 21–23 run selected sigma 0.10 but promoted nothing.
- (2026-07-26) Completed the exploration-noise and staged low-velocity plan.
  PPO exposes validated initial action variance; four 100k candidates isolated
  variance, entropy, and action range; the winner advanced through a 150k
  continuation and an independent three-seed 300k staged replication. Balance
  generalized, while locomotion remained inconsistent across seeds.
- (2026-07-26) Added the stochastic-balance exploration screen. PPO training
  now accepts a validated `log_std_init`, the GUI exposes it, and walker
  reports distinguish a one-seed balance gate from the final multi-seed
  locomotion promotion gate.
- (2026-07-26) Implemented and screened the balance-first walker iteration.
  Rendering found and the environment closed a raised-terrain torso-contact
  loophole. Walker telemetry now decomposes rewards and logs terminal behavior;
  curricula support conjunctive min/max metric gates and live action scaling.
  The explicit 28 kg preset plus three study ablations completed a one-seed
  100k screen and learned stable deterministic standing, but no candidate met
  the short-run locomotion threshold.
- (2026-07-26) Completed the focused walker promotion study: nine 300k-step
  trainings plus 20-episode deterministic/stochastic diagnostics. The
  equalized 24×128 rollout schedule removed the prior comparison confound, but
  all behavioral pass rates were zero. `curriculum_flat` ranked first and no
  preset was promoted.
- (2026-07-26) Implemented the post-promotion learning plan. Walker quality
  candidates now share a 24×128 PPO rollout schedule and must clear explicit
  episode-length, displacement, fall-rate, and launch-height gates. Arena
  studies now compare feasible combat with and without distance-progress
  shaping, report per-variant timeouts, and gate promotion on
  hits/damage/timeouts. Dense damage reward annealing waits for a configurable
  number of non-timeout outcomes; the GUI and shipped self-play template expose
  the gate.
- (2026-07-25) Completed promotion-scale learning validation: 15 walker runs
  at 300k steps and 18 arena runs at 30k steps, all with three seeds. Rendered
  walker rollouts confirmed partial stepping without launch/slide exploits but
  persistent falls. Arena probes showed that policies never closed to attack
  range and that baseline linear-falloff combat cannot produce a food-free KO
  within the energy budget, establishing the next mechanics/shaping work.
- (2026-07-25) The complete `src/` tree passes
  `mypy src --ignore-missing-imports`. Gymnasium, PettingZoo, SB3 vector-env,
  heterogeneous result-dict, callback, CLI, and config-loading boundaries now
  carry explicit types or runtime narrowing guards.
- (2026-07-25) End-to-end GUI validation now rejects whitespace-only
  experiment names before saving or launching, and a failed template save
  prevents the training request instead of being ignored.
- (2026-07-25) Runtime smoke validation now covers parallel GUI frame capture:
  headless workers advertise SB3-compatible render metadata while only worker
  0 renders. Evaluation checkpoint loading also honors `training.device`,
  avoiding accidental GPU selection for CPU-configured MLP policies, and
  configs without an optional `evaluation` section use the five-episode
  default instead of failing.
- (2026-07-19) Added resumable Priority 3 learning-quality studies. Walker
  studies compare reward and terrain curricula across seeds using zero-action,
  deterministic/stochastic, transfer, launch-height, and push-recovery
  diagnostics. Arena studies tournament resource variants before optional
  contested-food and body-collision candidates, with native-regime episode
  metrics kept distinct from common-arena Elo. Algorithm studies compare PPO,
  SAC, and TD3 with both equal-step and equal-wall-clock budgets. Readiness
  gates prevent short smoke results from changing shipped defaults.
- Deterministic/reproducible training, strict resume provenance, pinned direct
  dependencies, CPU-first MLP presets, and resumable sweeps/benchmarks.
- Durable SQLite run registry, GUI tuning queue, best-checkpoint evaluation,
  registry-backed run analysis, replay jobs, and league Elo jobs.
- (2026-07-19) Added registry operations tooling and broader run comparisons:
  the `registry` CLI inspects status/table counts, exports every SQLite table,
  and filter-prunes runs, analysis jobs, and missing artifact index rows with
  dry-run and unfiltered-prune safeguards. The GUI Analysis tab now charts
  persisted metric history and filters runs by text, experiment, status,
  algorithm, and environment.
- (2026-07-19) Registry-persisted analysis job lifecycles with GUI startup
  recovery:
  orphaned running jobs are marked interrupted, and recent jobs (with results)
  survive restarts and render in the Analysis tab.
- (2026-07-19) Completed arena wizard schema coverage: the `resources` group
  (all eight `ResourceRules` fields) plus `sim.collision_radius` and
  `sim.speed_size_exponent` are now authorable from the New Experiment wizard,
  so a resource-tuned arena no longer requires hand-edited YAML.
- Walker v2 observations, terrain curricula, reward rebalance, SAC/TD3
  baselines, and CPU throughput presets.
- N-agent arena evaluation/tournament/replay support, tournament-Elo morphology
  scoring, collision/resource mechanics, and warning-free shared-policy vector
  metadata handling.
- (2026-07-20) GUI frame capture renders environment 0 only (`env_method`,
  not the tiling `VecEnv.render()`) with a wall-clock capture throttle, and
  only worker 0 retains `render_mode: rgb_array`; other rollout workers and
  the best-model evaluation env stay headless. Headless rollout workers
  advertise uniform render metadata to satisfy SB3's vector-env contract
  without enabling their underlying renderers. GUI
  wizard schema gained `self_play`/`reward_annealing`/`curriculum` groups and
  arena `sensing_radius`/`attack_falloff` fields (resource settings remain
  open — see Priority 1), and `create_config` rejects an empty/whitespace
  `experiment_name`. `RewardAnnealingCallback` now pushes its scale once per
  rollout instead of every vector step. `run_multi_seed` defaults to
  sequential execution, with a warning, when a seed's own training already
  parallelizes via `num_envs > 1`. `WalkerBulletEnv` warns on unknown
  `reward`/`termination` keys, matching the arena's existing `battle_rules`
  warning.
- (2026-07-17) Retired mirror-return morphology scoring: `run_morphology_search`
  now defaults to `tournament_elo` and rejects an explicit
  `morphology_search.scoring: mean_return` with a clear error, since morphology
  search only targets the zero-sum `organism_arena_parallel` env, where a
  shared policy's mean return sums to ~0 by construction and ranked trials on
  noise rather than skill.

## Validation Standard

- Bug fixes: focused regression tests plus the narrowest relevant smoke test.
- Environment or observation changes: API tests and a short train/eval/replay
  smoke.
- Pipeline changes: full tests, Ruff, repository policy, and a CLI smoke.
- GUI workflow changes: API tests, frontend syntax check, and browser checks
  at desktop and mobile widths.
