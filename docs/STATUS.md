# Current Status

**Updated:** 2026-11-27 · **Branch:** `master` · **Restructure baseline:** `ae6f09b`

## Objective

A modular reinforcement-learning framework for training and evaluating agents
on PyBullet physics environments: PPO via Stable-Baselines3, two environment
families (single-agent bipedal walker, 2-agent organism arena), driven by YAML
experiment configs through one CLI, with a Flask GUI for experiment management.

## Current state

- Single CLI entry point (`python -m rl_framework.cli.main`) with eleven
  subcommands: `train`, `eval`, `arena-eval`, `arena-tournament`, `sweep`,
  `multi-seed`, `render-replay`, `morph-search`, `quality-study`, `registry`,
  `gui`.
- Python 3.11 or newer (`requires-python = ">=3.11"`, raised 2026-11-17). The
  legacy walker checkpoint's saved schedule only deserialises on 3.11.
- Walker env on PD position control by default; 240 Hz physics with
  `frame_skip=4` → 60 Hz control; contact-based termination.
- Walker and arena steps reject malformed or non-finite actions before
  changing simulator state. A walker physics failure ends the episode with
  a finite fall penalty and the last valid observation.
- Live config batches are validated before any fields are applied. A failed
  walker batch leaves the existing terrain queue and action latency intact.
- PyBullet walkers own separate clients. An explicit seed rebuilds that
  client's world for replay. Unseeded episode resets reuse pooled bodies.
- [Phase 3 robustness benchmarking](experiments/phase3_robustness/README.md)
  compares v18, v23, and v24 across five training seeds each. V24 led across
  the obstacle ladder. At 450 N, only 53 of 120 push episodes survived the
  recovery window even though all regained forward speed.
- [Phase 4 promotion gates](experiments/phase4_promotion/README.md) require
  obstacle gains and per-seed 450 N survival. V24 passed the obstacle gate
  on the archived panel and on a fresh one (2026-12-29); v25 did not. No
  family has cleared the push gate, so v23 remains the incumbent.
- **Per-episode terrain sampling** via `terrain.mix` (added 2026-08-11); the
  drawn terrain is reported in `info["terrain_preset"]`.
- **Terrain rebuilt 2026-11-14** after an audit found three defects (see the
  ledger entry of that date): uneven is a smooth heightfield in [0, height],
  obstacles tile the track, both span x = 0.6–25.6 m and are redrawn per
  episode from pooled bodies; the push acts at the torso COM for
  `duration_s` (default 0.1 s). Transfer-suite numbers before this date are
  not comparable with later ones.
- **Env structure refactor (2026-11-16, ADR-003):** `WalkerBulletEnv` split into
  terrain/robot/sensing/perturbations/config/observation modules; live
  parameters are declared on typed config and shared via
  `core/config/live_params.py`; arena rendering split out and `step` phased.
  Behaviour-preserving (rollouts diffed step-for-step against the old envs).
- Arena with self-play (parallelises across cores) and shared-policy
  (single-process only) paths, plus Bradley-Terry Elo tournament ranking.
- Arena self-play gives frozen opponents the same velocity readings as the
  parallel step API. Seeded resets replay empty-league opponents, and optional
  approach shaping uses a bounded potential across the attack boundary.
- Flask GUI with a config wizard.
- Roadmap Priority 1 (runtime and GUI performance) and Priority 2 (evaluation
  and operations) are **complete** per `docs/open_items_todo.md` (2026-08-06).

## Active work

The [core / physics / games restructure](plans/2026-11-12-core-physics-games-restructure.md)
has its Prompt 0 regression tests for environment rollouts, legacy checkpoints,
and callback order. Prompts 1 and 2 are complete: task registry hooks now
provide configuration validation, GUI schemas, evaluation, training environment
construction, and ordered task callbacks. Prompt 3 splits the quality-study
runner into task-contributed walker and arena studies. Prompt 4 moved the
modules into core, physics, and games and enforces their import boundaries.
Prompt 5 makes live updates strict, allows terrain changes at reset, and
updates gait timing when control timing changes. Prompt 6a passes
`training.policy_kwargs` through to fresh PPO, SAC, and TD3 policies.
Prompt 6b restores the saved curriculum level and cumulative overrides
before the first training reset. The remaining Prompt 6 items and the
independent audit are open.

Mixed-terrain generalisation study. Two negative results were recorded, then
**reopened** on 2026-11-14 because both ran on defective terrain:

| Version | Date | Result |
|---|---|---|
| v11 uneven-terrain continuation from the v9 flat result | 2026-11-18 re-run | Uneven falls ~60%→4–15% (5/5 seeds); transfers to 2 cm obstacles (4/5) but not 3/10 cm or push; no significant flat regression. "Specialisation" refuted. |
| v12 mixed-terrain | 2026-11-18 re-run | Still rejected (1/5 seeds meet criteria): flat regresses in 4/5 seeds and uneven is worse than v11. |

Baseline: three-seed v9 — 2/3 seeds pass gate v3, all three learned to run
(2026-08-05).

## Next

Priority 3 (learning quality and features) in `docs/open_items_todo.md` — the
first two priorities are closed, so this is the live section. Specific items
were **not** enumerated here; read the roadmap rather than trusting a summary.

The 2026-11-16 re-run was scored on 2026-11-18 (ledger entry of that date): v11
beats v12; mixed terrain stays rejected; 10 cm obstacles are 100% falls for
all 15 policies; the COM clearance metric is not the cause of the 21–26 mm
clearance (gap 1.8 mm). Swing-height telemetry (2026-11-18): the clearance
reward's `min(left, right)` discards 4–6 mm, but the v13 "pay both legs" run
was **not run** because its Step 0 gate failed: lift costs almost no flight
(share 0.003–0.072 < 0.3), so airtime is not what caps it. A per-component
regression then found that no reward term charges for lift at all (+1.4 to +2.6
reward per 10 mm, 5/5 seeds; observational). A forced-lift intervention then
showed that swing flexion offsets gain only +2–5 mm while falls climb to
80–95% (costly in 3/5 seeds). This establishes the cost of those pulses on
existing policies; balance as the unique cause of the natural clearance cap
remains unconfirmed. The clearance-reward line is closed. On
2026-11-20 the owner chose push recovery as the next target. **v14
(push-recovery continuation from v9) is pre-registered** in the ledger: Step 0
fall-timing telemetry on v9, then 5M steps under the transfer-suite push spec,
scored on 180 N push falls, two held-out push conditions, flat retention, and
forced-lift tolerance. It has now been run and scored (below).

**Single-push screening completed (2026-11-20):** 4,800 paired trials on five
v9 seeds, with exact pre-push replay verified. At 180 N, lateral excess falls
are +3.8–19.4 points versus matched unpushed windows; the lateral-minus-sagittal
gap reaches 10 points in 3/5 seeds (registered hypothesis holds). Forward
pushes also show a smaller deficit in 3/5 seeds. No 180 N fall occurs within
0.5 s; conditional medians are roughly 1–1.3 s. Double-support triggers are
at least as vulnerable as flight in this exploratory sample. Evidence is
retained in `docs/experiments/push_diagnostic_2026-11-20/`.

**v14 Step 0 completed (2026-11-27):** 335 falls in 500 v9 episodes under
repeated 180 N pushes. In complete cycles, 44.9% of falls were within 1 s of
the last push (95% interval 39.3–50.5%), yielding the registered
delayed/cumulative classification. Terminal roll sign agreed with the last
push in 28.4% of post-push falls, while world-axis torso tilt agreed in 87.9%.
Evidence is in `docs/experiments/v14_step0_2026-11-27/`.

**v14 result (2026-11-27): adopted as the new walker base** (superseded 2026-12-05 by v18; see below). 180 N push falls
fell in 5/5 seeds (pooled 336 → 131 of 500), and both held-out conditions
improved in 5/5 (240 N: 475 → 325; 90-step schedule: 395 → 174). Flat falls
(31 → 34) and displacement (−7.6% to +4.6%) stayed within the retention bounds.
H-balance was refuted: forced-lift falls at dose 0.4 improved in 0/5 seeds, and
seed 25 got significantly worse. Flat return was not scored. As evaluated it
fell 3–14% in all seeds, but see the scoring artefact below. 3 cm and 10 cm
obstacles remain at 98–100% falls on the repeated courses. The subsequent
first-obstacle diagnostic sets the next target.

**Return-scoring artefact (found 2026-11-27).** The evaluation env scores v9,
and every config whose `velocity_target_ramp` start differs from its end, at
the ramp's *start* target (v9: 0.15 m/s, not 1.0). Falls, displacement and gait
metrics are unaffected; return comparisons are not like-for-like. **Fixed the
same day:** every walker evaluation path now scores ramped configs at the
ramp's end target (`TaskSpec.evaluation_env_config`), so returns recorded
before the fix for ramped configs are not comparable with later ones. v9's
registered returns were re-scored at 1 m/s the same evening (ledger "Ramp-End
Rescore"). Every v14 − v9 delta moves 30–85 in v14's favour; no verdict changes.
v10 and `walker_low_velocity_candidate`, retrained from scratch on seeds 21–25 and
scored at 1 m/s, change nothing (ledger, 2026-11-28). v10 matches v9 and loses to
v14 under every push condition in 5/5 seeds. Low-velocity falls in 35% of flat
episodes. A slower gait does *not* explain its better push survival than v9 and v10 (ledger, 2026-11-28, pre-registered and refuted). It is only 3–10% slower, and matching on pre-push velocity leaves its advantage intact. What differs is cadence: it steps at about 6.5 Hz, against about 4 Hz. Whether cadence explains its push survival was pre-registered and came out inconclusive. Within a policy, faster-stepping episodes survive pushes slightly more often (r 0.03–0.07), but the intervals for v9 and v10 include 0. v14 survives best at v9's cadence. A cadence-shaping continuation of v14 (v16: gait clock 0.55 → 0.31 s, about 6.5 touchdowns/s) was pre-registered, trained and scored (ledger, 2026-11-30). It came out **inconclusive**, and v14 is retained. v16 stepped at 6.3–6.4 Hz in every seed (gate passed). Its push_180 falls dropped in all five seeds, but only 3/5 cleared the per-seed Wilson rule. The pooled paired difference is −19.6 points [−24.0, −15.2]. Flat retention passed. Uneven terrain and the forced-lift probe got worse in some seeds. The gain is not attributed to cadence: an unchanged-v14 5M continuation is the missing control. That control was pre-registered, trained and scored (ledger, 2026-11-30), and **cadence is credited**. On push_180, v16 − control is −16.6 points [−21.0, −12.6], with v16 lower in 5/5 seeds. Extra training alone gave −3.0 [−8.2, +2.0]. The clock change accounts for about 85% of v16's gain. v14 stays adopted until a registered adoption test of v16 on fresh episode seeds. That test ran on 200 unseen episodes per seed (ledger, 2026-11-30), and **v16 is not adopted**. The push gain replicates, at −21.4 points [−24.6, −18.4] with 5/5 seeds, and flat retention passes. But seed 25 collapses on uneven terrain (192/200 falls) and forced lift (194/200), and forced lift regresses pooled (+15.6 [+12.2, +18.9]; seed 21 also clearly regresses). v14 stays adopted. v16 is the reference push specialist. v17, which continues v16 with 2.5 cm uneven terrain in half the training episodes, was pre-registered, trained and scored on fresh episode seeds 3,000,000 + 1000·s (ledger, 2026-12-01), and **is not adopted**; v14 stays adopted. The cadence gate passes (6.4 Hz in 5/5), the push gain holds against v14 (−23.0 points [−26.3, −19.7], 5/5 seeds) and is kept against v16 (+1.7 [−0.4, +3.8]), and flat and uneven retention pass (uneven −40.3 points; seed 25 recovers from 190 to 9 falls). Forced lift is the only failure: +20.1 [+16.4, +23.8] pooled, seeds 21, 22 and 25 clearly regressed, and no better than v16. Uneven training does not transfer to swing-leg perturbations. v17 replaces v16 as the reference cadence policy. The registered next arm, v18, continues v17 with a training-time swing-leg perturbation (`environment.swing_perturbation`: forced-lift pulses on 25% of raw lift-offs, dose 0.2–0.6, 8 steps; evaluation envs drop it). It is pre-registered (ledger, 2026-12-02) with v17's rules against v14 on fresh episode seeds 4,000,000 + 1000·s; forced lift is now in-distribution. It was trained and scored (ledger, 2026-12-05), and **v18 is adopted, replacing v14 as the walker base**. Every registered rule passes: gate 6.3–6.4 Hz in 5/5; push_180 v18 − v14 −22.3 points [−25.4, −19.2] with 5/5 seeds; flat 5/5; uneven −40.0 [−43.3, −36.7]; forced lift −18.5 [−21.7, −15.3], no seed regressed. Against v17 the push and uneven gains are kept and forced lift improves by −38.8 [−42.1, −35.4]. Forced lift is in-distribution for v18. A held-out swing-perturbation probe (dose 0.7, late, reverse, stance-leg and hip-only pulses against v14 and v17; `scripts/walker_swing_probe.py`) was pre-registered and run (ledger, 2026-12-05), and **H-swing-general holds**: held-out v18 − v17 −17.1 points [−18.5, −15.6], 5/5 seeds, generalising to all five probes. Against v14 there is no net held-out gain (+0.4 [−1.1, +1.9]); v18's gain over v17 mostly recovers the cadence lineage's swing-robustness loss. **Known weakness:** foot-down (`reverse`) swing pulses, where v18 falls more than v14 (+8.8 [+5.4, +12.3]); stance-leg pulses are also worse than v14 (+6.1, not flagged). Evidence in `docs/experiments/v18_swing_probe_2026-12-05/`. The registered next arm targets obstacles. Checkpoints: `outputs/walker_reward_v18_swing_perturbation_continuation/seed_<s>/checkpoints/final_model.zip` (backed up under `~/checkpoint_backups/MLenvironment/`); evidence in `docs/experiments/v18_swing_perturbation_2026-12-04/`. Rescored at a common 1 m/s target, v14's flat return is
0.6–12% below v9's, which is significant in 3/5 seeds. Per-step velocity
telemetry shows that backward motion is negligible. v14 overspeeds *less* than
v9 in 4/5 seeds, so the earlier "speed clipped outside 0–1 m/s" share was
entirely the artefact. 38% of the corrected gap is consistent charges for
flight, orientation, action rate, action size and touchdown rate. The rest is
seed-specific. v14's flat gait uses 10–23% larger actions and more flight. Checkpoints are in
`outputs/walker_reward_v14_push_continuation/seed_<s>/checkpoints/final_model.zip`;
evidence is in `docs/experiments/v14_push_2026-11-27/`.

**First-obstacle diagnostic (2026-11-27).** Across 500 matched triplets,
491 flat, 343 single-box 2 cm, and 194 single-box 3 cm replays crossed and
survived 60 more steps. Among 297 adverse 3 cm pairs, 201 fell before
crossing after loaded front-face foot contact (67.7%, 95% interval
62.9–72.5%) and 79 fell within 60 steps after crossing. The registered
3 cm hypothesis holds pooled. v14 has shin collision disabled. Evidence
is in `docs/experiments/v14_first_obstacle_2026-11-27/`.

**Last walker experiment:** v19 (ledger, 2026-12-05/06). It adds
fixed-height 2.5 cm obstacles to the adopted v18 walker's training mix
and keeps push, uneven, and swing-perturbation practice. Adoption depends
on 3 cm passage with recovery, repeated 3 cm falls, and retention.
Training ran on December 5 from the five v18 final checkpoints and
finished at 18:36Z (35.0M steps per seed; hashes in `training_complete.txt`).
The evaluator and scorer (`scripts/walker_v19_evaluation.py`,
`scripts/walker_v19_score.py`) were frozen at commit 2b88597 before any v19
final checkpoint existed and before any evaluation on the registered block
(the freeze addendum's "before any v19 checkpoint exists" is corrected in the
ledger: seed 21's intermediate checkpoints already existed). The registered
evaluation finished for seeds 21–25 and was scored under a pairing deviation registered before scoring. **Result: primary inconclusive (3/5 seed wins); v19 is not adopted.** Single 3 cm box success rose from 53.8% to 72.3% and the 2/3 cm courses improved, but push_180, push_strong, push_timing and forced-lift retention failed (+5.9 to +13.6 points). v18 remains the adopted walker.
The launch record is in `docs/experiments/v19_obstacle_continuation_2026-12-05/`.

**v20 evaluated.** Single 3 cm box passage improved in 4/5 seeds. The
repeated-course gate and retention on pushes and uneven ground failed.
v18 remains adopted. The matched course replay found gains at box 1
(64.1% → 80.2% conditional clearance) and across boxes 2–4 (62.8% → 75.0%).
Box 2 accounted for v20's largest number of falls before clearing a box.
The registered scoring is in
`docs/experiments/v20_obstacle_push_protected_2026-12-06/`. The replay evidence is in
`docs/experiments/v20_repeated_course_replay_2026-12-13/`.

**v21 evaluated.** Action matching preserved v18's push recovery and cut
180 N push falls by 17.0 points versus the matched control. The teacher
passed all retention checks. It won 0/5 seeds on repeated 3 cm course
falls and the control won 1/5, below the 3/5 requirement. v18 remains
adopted. Evidence is in `docs/experiments/v21_obstacle_matched_2026-12-13/`.

**v22 push teacher with obstacles at a third of workers: refuted (2026-12-15).**
The teacher arm passed every retention check but won 0/5 seeds on repeated
3 cm course falls (pooled −0.6 points vs v18, CI [−2.3, +1.2]). It was
indistinguishable from the v21 teacher. The control cut course falls by 8.9
points (2/5 seed wins) but regressed on every push condition. v18 remains
adopted. Evidence is in `docs/experiments/v22_teacher_obstacle_third/`.

**Next walker experiment: v23, pre-registered.** One new arm: v22's mix with
a quarter-strength push teacher (one update per rollout instead of four),
seeds 21–25. The v22 control and teacher are reused as the 0- and 4-update
points of a dose series. The evaluator and scorer are frozen at 678af16.
Result 2026-12-20: course gate holds (3/5 seeds), all retention checks pass,
adopted by the registered rule; see the ledger and
`docs/experiments/v23_weak_teacher/scores.json`.

**v23 result (2026-12-20): adopted as the new walker base, replacing v18.**
It won the course on 3/5 seeds (3 cm course falls −7.5 points vs v18,
[−9.4, −5.6]), and every retention check passed. Falls under 240 N
pushes (push_strong) are 5.4 points lower than v18's (replicated, see below). In the dose series, the course gain shrinks with teacher
strength, while one update per rollout already protects push recovery.
Checkpoints:
`outputs/walker_reward_v22_teacher_obstacle_third_weak_teacher/seed_<s>/checkpoints/final_model.zip`
(backed up under `~/checkpoint_backups/MLenvironment/`). The evaluation was run
against c8f3a74, because 1913557 changed seeded resets.

**v23 push_strong replication (2026-12-22): holds, at about half the original
size.** On fresh episodes under current master, v23 falls 5.4 points less than
v18 under 240 N pushes ([−7.95, −2.75], 4/5 seeds). The
original unregistered estimate was −11.0; cite −5.4. Seed 23 showed no gain
here, but did on a later diagnostic block (−10.0 ± 3.0), so it is not treated
as an exception. Evidence is in
`docs/experiments/v23_push_strong_replication/` and
`docs/experiments/v23_seed23_push_diagnostic_2026-12-22/`.

**v24 result (2026-12-24): not adopted; v23 stays the base.** Another 5M steps
from v23 cleared +0.26 [+0.11, +0.41] more boxes on the 3 cm course, but only
1/5 seeds won and the pooled gain is under the registered +0.3 floor, so the
course gate is refuted. Every retention check passed. v24 also fell less than
v23 under pushes, on uneven ground and in forced lift; those are reported
comparisons, not replicated findings. Evidence is in
`docs/experiments/v24_weak_teacher_continuation/`.

**v25 result (2026-12-29): adopted as the walker training base, replacing v23.**
v24's design with 4 of the 8 uneven workers moved to the 3 cm course (8 push /
4 uneven / 12 obstacle), from v23. It clears +0.35 [+0.24, +0.46] more boxes
than v23, 3/5 seeds win, none loses, and every retention check passes. The new
mix is **not** credited: v25 − v24 is +0.04 [−0.07, +0.15]. v24 meets the same
numeric gate on these episodes and falls slightly less than v25 under pushes
(reported, not scored). On a fresh Phase 4 panel v25 **failed both promotion
gates**, so v23 remains the incumbent there. Evidence is in
`docs/experiments/v25_obstacle_half/`.

**v26 result (2026-12-31): not adopted; v25 stays the training base.** From
v25, four workers moved from obstacles to 375 N pushes, with a matched control
at 180 N. Survival at 450 N rose by only +3.4 points [+0.7, +6.3] over v25, with
2/5 seeds winning, against a registered floor of +15: inconclusive by rule. The
push force **is** credited, +5.5 [+2.9, +8.2] over the control. Retention failed
in seed 22 (push timing and 3 cm course falls). Evidence is in
`docs/experiments/v26_strong_push/`.

**450 N fall diagnostic (2026-12-31, exploratory).** The falls are mostly a
learned left-right imbalance, not a limit of the body. v26 seed 25 survives 93%
of pushes to one side and 16% to the other; reflected left-to-right, the same
policy survives 91% on the weak side. Hip roll is not required at 450 N. The
registered case also pushes at only one gait phase. Suggested v27: symmetric
training, scored in both directions over several phases (not registered).
Evidence is in `docs/experiments/v26_450N_fall_diagnostic_2026-12-31/`.

Research decisions the 2026-11-14 review raised and left to the owner: whether
lateral push recovery is in scope (the robot has no hip roll; v14 assumes yes
because the owner chose the target the lateral suite measures), a multi-seed
capacity comparison now that `training.net_arch` exists, a frozen gate with
held-out seeds, and a phase-indexed swing-height reference.

## Blockers

None identified from repository evidence.

## Known problems

- Obstacle results stay optimistic unless `sim.limb_collision: true`; it is
  off by default so existing checkpoints keep their physics.
- Contact caching cut a walker step only ~5% (491 → 465 µs measured); most of
  the remaining overhead is outside contact queries and was not profiled.
- Shared-policy arena (`self_play.enabled: false`) is single-process only; a
  guard rejects `num_envs > 1`.
- `SubprocVecEnv` cannot be smoke-tested from a stdin heredoc.
- The root-level `rl_framework/` path shim is gone (ADR-004). Setup is now
  `pip install -r requirements-lock.txt` then `pip install --no-deps -e .`.
  Running a script from a bare checkout without installing fails with
  `ModuleNotFoundError` by design.

## Validation state

| Check | Status |
|---|---|
| `pytest -q --cov=src/rl_framework --cov-fail-under=60` | Passed locally on Python 3.11 on 2026-11-27: 659 tests, 85.68% coverage; multiprocessing required sandbox escalation. |
| `ruff check src tests scripts` | Passed locally. |
| `python scripts/check_repo_policy.py` | Passed locally. |
| `mypy src --ignore-missing-imports` | Clean; **blocking** in CI since 2026-11-14. |
| Learning results | v14 adoption and the five-seed first-obstacle diagnostic are recorded. v15 is pre-registered. Returns recorded before 2026-11-27 for ramped configs (v9 and earlier) were scored at the ramp start. The evaluation tooling now uses the ramp end, and v9's registered returns have been re-scored at 1 m/s (no verdict changed). v2–v8 have no checkpoints. v10 and low-velocity were retrained on five seeds and added to the 1 m/s table: v14 remains ahead under pushes. The slower-gait explanation of low-velocity's push survival was tested and refuted: cadence differs, not speed. The cadence follow-up was inconclusive. The intervention, v16 (a cadence-shaping continuation of v14), was inconclusive: 3/5 per-seed wins, pooled push_180 −19.6 points, and v14 retained. The unchanged-v14 control credits the gain to cadence (v16 − control −16.6 points [−21.0, −12.6]). The fresh-episode adoption test did not adopt v16: the push gain replicates, but uneven and forced-lift retention fail. v17 (v16 plus uneven terrain) was not adopted: push, flat and uneven pass, forced lift fails. v18 (v17 plus a training-time swing-leg perturbation) is **adopted** and replaces v14: every registered rule passes, including forced lift (in-distribution). |

Full evidence breakdown, including why "tests pass" is not "the hypothesis
held": [`VALIDATION.md`](VALIDATION.md).

## Unverified

- The purpose of the root-level `rl_framework/__init__.py`.
- Whether the 75 directories under `outputs/` correspond to the runs described
  in the learning history. `outputs/` is gitignored, so this cannot be
  reconstructed from the repository.
- Whether the duplicated skills under `.claude/skills/` and `.agents/skills/`
  (eval-policy, render-policy, repo-check) are intentionally mirrored or have
  drifted. They were byte-identical on 2026-08-17.

## Recent decisions

| Date | Decision | Evidence |
|---|---|---|
| 2026-11-17 | Removed stale `__all__` from `src/rl_framework/__init__.py` (it named nonexistent modules) | `src/rl_framework/__init__.py` |
| 2026-11-17 | Python floor raised to 3.11 to match CI and the Docker image | `pyproject.toml`, README, `tests/test_legacy_checkpoints.py` |
| 2026-11-17 | Arena config reference corrected to the 13-D observation and strict key validation | `docs/organism_arena_config.md`, `games/arena/validation.py` |
| 2026-11-17 | Validation key sets derived from the config types; arena rule types moved to `games/arena/config.py`; GUI defaults that differ from the dataclasses recorded, not changed (owner decision) | ADR-005, `tests/test_config_contract.py`, fixed-seed rollout digest identical at `4cbd89a` |
| 2026-11-14 | Terrain and push rebuilt; v11/v12 conclusions reopened; config typos and `control: null` now fail | `reviews/code_review_2026-11-14.md`, ledger |
| 2026-08-13 | v12 mixed-terrain hypothesis refuted; recorded rather than discarded | commit `aecf61d`, `docs/walker_learning_history.md` |
| 2026-08-11 | Terrain variation via per-episode `terrain.mix`, not curriculum | commit, `AGENTS.md` |
| 2026-08-10 | v11 result characterised as specialisation, not generalisation | `docs/walker_learning_history.md` |
| 2026-08-06 | Historical review findings folded into the completed summary so finished work stops reading as pending | `docs/open_items_todo.md` |

`docs/walker_learning_history.md` is append-only and is the canonical ledger
for *experiment* results, including failed hypotheses. *Architectural* decisions
now live in [`decisions/`](decisions/) — ADR-001 records terrain sampling over
curriculum.

## Deep context

| Topic | Document |
|---|---|
| Agent instructions | [`AGENTS.md`](../AGENTS.md) |
| Validation evidence | [`VALIDATION.md`](VALIDATION.md) |
| Decision records | [`decisions/`](decisions/) |
| Active roadmap | [`open_items_todo.md`](open_items_todo.md) |
| Walker decision ledger (canonical) | [`walker_learning_history.md`](walker_learning_history.md) |
| Arena config reference | [`organism_arena_config.md`](organism_arena_config.md) |
| Learning quality studies | [`learning_quality_studies.md`](learning_quality_studies.md) |
| Training presets | [`training_presets.md`](training_presets.md) |
| Env review | [`organism_env_review_2026-06-09.md`](organism_env_review_2026-06-09.md) |
| Visualization | [`../VISUALIZATION_GUIDE.md`](../VISUALIZATION_GUIDE.md) |
