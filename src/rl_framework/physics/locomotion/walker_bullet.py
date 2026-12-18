"""Bipedal walker environment (PyBullet, PD position control).

This module only orchestrates ``reset`` and ``step``. The parts that used to
live in one 1,400-line class are separate modules:

- ``config``         typed config + the derived live-parameter set
- ``terrain``        spec parsing, per-episode mix, pooled bodies, heightfield
- ``robot``          body geometry and construction
- ``sensing``        per-step contact/foot snapshot
- ``perturbations``  pushes, domain randomisation, action latency
- ``observation``    named observation layout and ``info`` schema
- ``dynamics`` / ``rewards`` / ``terminations`` / ``gait``  (unchanged)
"""

from __future__ import annotations

from copy import deepcopy
from math import isfinite
from typing import Any

import gymnasium as gym
import numpy as np
import pybullet as p
import pybullet_data
from gymnasium import spaces

from rl_framework.core.config.config_merge import get_section, set_nested
from rl_framework.physics.locomotion.config import (
    LIVE_PARAM_SET,
    LIVE_PARAMS,
    VALID_CLEARANCE_POINTS,
    DomainRandomizationConfig,
    SwingPerturbationConfig,
    GaitConfig,
    ObservationConfig,
    ResetRandomizationConfig,
    SimConfig,
    build_dataclass_section,
)
from rl_framework.physics.locomotion.dynamics import (
    JOINT_INDICES,
    REST_POSE,
    WalkerDynamics,
)
from rl_framework.physics.locomotion.gait import WalkerGaitTracker
from rl_framework.physics.locomotion.observation import STEP_INFO_KEYS, ObservationLayout
from rl_framework.physics.locomotion.perturbations import (
    ActionLatency,
    DomainRandomizer,
    SwingPerturber,
    PushController,
)
from rl_framework.physics.locomotion.rewards import VELOCITY_MODES, WalkerReward
from rl_framework.physics.locomotion.robot import (
    TORSO_STAND_Z,
    build_robot,
)
from rl_framework.physics.locomotion.sensing import FootSensor
from rl_framework.physics.locomotion.terminations import WalkerTermination
from rl_framework.physics.locomotion.terrain import (
    TerrainManager,
    uneven_profile,
)
from rl_framework.physics.locomotion.validation import validate_terrain_config

__all__ = ["LIVE_PARAMS", "VALID_CLEARANCE_POINTS", "WalkerBulletEnv"]

_REWARD_COMPONENT_NAMES = (
    "alive",
    "velocity",
    "orientation",
    "action",
    "fall",
    "gait_step_progress",
    "swing_touchdown_progress",
    "stance_slip",
    "action_rate",
    "swing_clearance",
    "touchdown_clearance",
    "bilateral_clearance",
    "phase_contact",
    "phase_double_support",
    "touchdown_rate",
    "flight",
    "double_support",
    "gait_symmetry",
)


class WalkerBulletEnv(gym.Env):
    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 60}

    TORSO_STAND_Z = TORSO_STAND_Z
    uneven_profile = staticmethod(uneven_profile)

    def __init__(self, cfg: dict[str, Any]):
        super().__init__()
        self.cfg = cfg
        self.render_mode = cfg.get("render_mode")
        self._connection = p.connect(p.GUI if self.render_mode == "human" else p.DIRECT)
        if self._connection < 0:
            raise RuntimeError("Could not open a PyBullet client for the walker")
        try:
            self._configure(cfg)
        except Exception:
            self.close()
            raise

    def _configure(self, cfg: dict[str, Any]) -> None:
        seed = cfg.get("seed", 0)
        self._rng = np.random.default_rng(seed)

        # get_section everywhere: the GUI wizard sometimes writes
        # `key: null` for nested groups, which would otherwise crash
        # .get(...) chains.
        self.sim = SimConfig.from_dict(get_section(cfg, "sim"))
        self.dynamics = WalkerDynamics(
            max_torque=self.sim.max_torque,
            control_mode=self.sim.control.mode,
            position_gain=self.sim.control.position_gain,
            velocity_gain=self.sim.control.velocity_gain,
        )
        self.reward_fn = build_dataclass_section(cfg, "reward", WalkerReward)
        self.termination = build_dataclass_section(
            cfg, "termination", WalkerTermination
        )
        self.obs_config = ObservationConfig.from_dict(get_section(cfg, "observation"))
        self.layout = ObservationLayout.from_config(self.obs_config)
        self._obs_size = self.layout.size
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(self._obs_size,), dtype=np.float32
        )
        self.action_space = spaces.Box(
            low=-1.0, high=1.0, shape=(10,), dtype=np.float32
        )
        self._previous_action = np.zeros(self.action_space.shape, dtype=np.float32)

        self.domain_rand = DomainRandomizationConfig.from_dict(
            get_section(cfg, "domain_randomization")
        )
        self._reset_rand = ResetRandomizationConfig.from_dict(
            cfg.get("reset_randomization") or {}
        )
        self._latency = ActionLatency()
        self._randomizer = DomainRandomizer(self._connection)
        self._pushes = PushController(self._connection)
        self.swing_perturbation = SwingPerturbationConfig.from_dict(
            get_section(cfg, "swing_perturbation")
        )
        self._swing = SwingPerturber(self.swing_perturbation, seed)

        self.terrain = TerrainManager(
            self._connection,
            get_section(cfg, "terrain"),
            seed=seed,
            friction=lambda: self.sim.friction,
        )
        # A live terrain update staged until the next reset().
        self._pending_terrain: dict[str, Any] | None = None

        self.gait = GaitConfig.from_dict(get_section(cfg, "gait"))
        self._gait_phase = 0.0
        self._gait_tracker = WalkerGaitTracker(
            touchdown_debounce_steps=self.gait.touchdown_debounce_steps,
            control_timestep=self.sim.timestep * int(self.sim.frame_skip),
            min_swing_duration=self.gait.min_swing_duration,
            min_foot_clearance=self.gait.min_foot_clearance,
        )
        self.sensor = FootSensor(
            self._connection,
            clearance_point=self.gait.clearance_point,
            support_body_ids=lambda: {self.plane_id, *self.terrain.body_ids},
        )

        self.step_count = 0
        self.robot_id = -1
        self.plane_id = -1
        # Nominal masses captured after createMultiBody; domain randomization
        # scales each link from its own baseline.
        self._nominal_masses: dict[int, float] = {}
        # Pre-allocated obs buffer; _get_obs() writes in-place and returns a
        # copy so VecEnv cannot mutate the buffer through the returned array.
        self._obs_buf = np.zeros(self._obs_size, dtype=np.float32)
        self._episode_start_x = 0.0
        self._episode_abs_tilt = 0.0
        self._episode_action_l2 = 0.0
        self._episode_reward_components: dict[str, float] = {}

    # -- read-only views kept for tests/diagnostics ---------------------
    @property
    def _action_scale(self) -> float:
        return self.sim.action_scale

    @property
    def _terrain_preset(self) -> str:
        return self.terrain.preset

    @property
    def _terrain_body_ids(self) -> list[int]:
        return self.terrain.body_ids

    @property
    def _push_force(self) -> float:
        return self.terrain.push.force

    @property
    def _push_interval_steps(self) -> int:
        return self.terrain.push.interval_steps

    @property
    def _push_start_step(self) -> int:
        return self.terrain.push.start_step

    def _foot_link_states(self) -> list[tuple]:
        return self.sensor.link_states()

    def _sole_heights(self, states: list[tuple] | None = None):
        return self.sensor.sole_heights(states)

    def _foot_positions(self, states: list[tuple] | None = None):
        return self.sensor.positions(states)

    def _expected_stance(self, phase: float) -> tuple[bool, bool]:
        """Reference contact schedule at a gait phase.

        Right leg is in stance over ``[0, stance_duty)``; the left leg follows
        the same window half a cycle later. With ``stance_duty`` above 0.5 the
        two windows overlap, producing double support and no flight phase.
        """
        duty = self.gait.stance_duty
        right = (phase % 1.0) < duty
        left = ((phase + 0.5) % 1.0) < duty
        return bool(right), bool(left)

    # -- world ------------------------------------------------------------
    def _build_world(self) -> None:
        cid = self._connection
        p.resetSimulation(physicsClientId=cid)
        p.setTimeStep(self.sim.timestep, physicsClientId=cid)
        p.setAdditionalSearchPath(pybullet_data.getDataPath(), physicsClientId=cid)
        p.setGravity(0, 0, self.sim.gravity, physicsClientId=cid)
        self.plane_id = p.loadURDF("plane.urdf", physicsClientId=cid)
        self.terrain.reset_pools()
        self.terrain.build()
        self.robot_id, self._nominal_masses = build_robot(
            cid,
            mass=self.sim.mass,
            friction=self.sim.friction,
            limb_collision=self.sim.limb_collision,
            dynamics=self.dynamics,
        )
        self.sensor.robot_id = self.robot_id

    def _get_obs(
        self,
        pos=None,
        quat=None,
        lin_vel=None,
        ang_vel=None,
        foot_contacts: tuple[bool, bool] | None = None,
    ) -> np.ndarray:
        # Callers that have already queried PyBullet (e.g. step()) pass the
        # values in to avoid a second round-trip; reset() and render() let them
        # default to None and we query here for backward compatibility.
        if pos is None or quat is None:
            pos, quat = p.getBasePositionAndOrientation(
                self.robot_id, physicsClientId=self._connection
            )
        if lin_vel is None or ang_vel is None:
            lin_vel, ang_vel = p.getBaseVelocity(
                self.robot_id, physicsClientId=self._connection
            )
        joint_states = p.getJointStates(
            self.robot_id, JOINT_INDICES, physicsClientId=self._connection
        )
        cfg = self.obs_config
        # Order here must match ObservationLayout.from_config.
        values: list[float] = []
        values.extend((pos[2],) if cfg.coordinate_free else pos)
        values.extend(quat)
        values.extend(lin_vel)
        values.extend(ang_vel)
        values.extend(s[0] for s in joint_states)
        values.extend(s[1] for s in joint_states)
        values.extend((self._randomizer.mass_scale, self._randomizer.friction_scale))
        if cfg.version == "v2":
            if foot_contacts is None:
                foot_contacts = self.sensor.foot_contacts()
            values.extend(float(contact) for contact in foot_contacts)
        if cfg.include_previous_action:
            values.extend(self._previous_action)
        if cfg.include_gait_phase:
            angle = 2.0 * np.pi * self._gait_phase
            values.extend((float(np.sin(angle)), float(np.cos(angle))))
        self._obs_buf[:] = values
        noise = self.domain_rand.sensor_noise_std
        if noise > 0.0:
            obs = self._obs_buf + self._rng.normal(
                0.0, noise, size=self._obs_size
            ).astype(np.float32)
        else:
            obs = self._obs_buf.copy()
        return obs

    # -- reset ------------------------------------------------------------
    def reset(self, *, seed: int | None = None, options: dict[str, Any] | None = None):
        super().reset(seed=seed)
        if seed is not None:
            self._rng = np.random.default_rng(seed)
            self.terrain.reseed(seed)
            self._swing.reseed(seed)

        # Draw this episode's terrain before anything builds it, so the first
        # reset and every later one go through the same path.
        pending = self._pending_terrain
        terrain_changed = pending is not None
        if pending is not None:
            self.terrain.set_mix_from(pending)
            self._pending_terrain = None
        self.terrain.sample(self._rng)

        # An explicit seed restarts the world as well as the RNGs. Changing
        # poses alone can leave Bullet's collision state dependent on previous
        # episodes. Unseeded resets within a run still reuse pooled bodies.
        if self.robot_id < 0 or seed is not None:
            self._build_world()
        elif self.terrain.mix or terrain_changed or self.terrain.varies_per_episode():
            # World already exists: swap only the terrain bodies.
            self.terrain.rebuild()
        self._randomizer.apply(
            self.domain_rand,
            self._rng,
            self.robot_id,
            self._nominal_masses,
            self.sim.friction,
        )
        self.step_count = 0
        self._pushes.reset()
        self._swing.reset()
        action_shape = self.action_space.shape
        if action_shape is None:
            raise RuntimeError("Walker action space must have a fixed shape")
        self._latency.reset(self.domain_rand.action_latency_steps, action_shape)

        pos_noise = self._reset_rand.position_xy_noise
        yaw_noise = self._reset_rand.yaw_noise
        # +5 mm clearance avoids the knife-edge ground contact at z=0 (foot
        # bottom and plane top would otherwise coincide and produce solver pop).
        start_pos = [
            float(self._rng.uniform(-pos_noise, pos_noise)),
            float(self._rng.uniform(-pos_noise, pos_noise)),
            self.TORSO_STAND_Z + 0.005,
        ]
        yaw = float(self._rng.uniform(-yaw_noise, yaw_noise))
        quat = p.getQuaternionFromEuler([0.0, 0.0, yaw])
        cid = self._connection
        p.resetBasePositionAndOrientation(
            self.robot_id, start_pos, quat, physicsClientId=cid
        )
        # Zero out residual base velocity from the prior episode.
        p.resetBaseVelocity(
            self.robot_id, [0.0, 0.0, 0.0], [0.0, 0.0, 0.0], physicsClientId=cid
        )
        # Start in the slightly-crouched rest pose, not locked-straight pillars.
        for j in JOINT_INDICES:
            p.resetJointState(
                self.robot_id,
                j,
                targetValue=float(REST_POSE[j]),
                targetVelocity=0.0,
                physicsClientId=cid,
            )
        # resetJointState re-engages the implicit motor; silence it again
        # before issuing any PD or torque command.
        self.dynamics.disable_velocity_motors(self.robot_id, physicsClientId=cid)

        # Settle phase: let the robot reach equilibrium under PD before the
        # first observation, so step 0 isn't mid-fall from a transient.
        if self.sim.settle_steps > 0:
            self.dynamics.hold_rest_pose(self.robot_id, physicsClientId=cid)
            for _ in range(self.sim.settle_steps):
                p.stepSimulation(physicsClientId=cid)

        settled_pos, _ = p.getBasePositionAndOrientation(
            self.robot_id, physicsClientId=cid
        )
        self._episode_start_x = float(settled_pos[0])
        self._episode_abs_tilt = 0.0
        self._episode_action_l2 = 0.0
        self._episode_reward_components = dict.fromkeys(_REWARD_COMPONENT_NAMES, 0.0)
        foot_contacts = self.sensor.foot_contacts()
        action_size = self.action_space.shape[0] if self.action_space.shape else 10
        self._gait_tracker.reset(
            initial_contacts=foot_contacts,
            action_size=action_size,
        )
        self._previous_action.fill(0.0)
        self._gait_phase = 0.0
        obs = self._get_obs(foot_contacts=foot_contacts)
        if not np.isfinite(obs).all() or not np.isfinite(settled_pos).all():
            raise FloatingPointError("Walker physics diverged during reset")
        self._last_valid_obs = obs.copy()
        self._last_valid_info: dict[str, Any] = {
            "x_position": self._episode_start_x,
            "z_position": float(settled_pos[2]),
        }
        return obs, {}

    # -- step -------------------------------------------------------------
    def _read_base_state(self):
        """Return the base state and whether any component is non-finite."""
        cid = self._connection
        pos, quat = p.getBasePositionAndOrientation(self.robot_id, physicsClientId=cid)
        lin_vel, ang_vel = p.getBaseVelocity(self.robot_id, physicsClientId=cid)
        diverged = not np.isfinite((*pos, *quat, *lin_vel, *ang_vel)).all()
        return pos, quat, lin_vel, ang_vel, diverged

    def step(self, action: np.ndarray):
        sim = self.sim
        action = np.asarray(action, dtype=np.float32)
        if action.shape != self.action_space.shape or not np.isfinite(action).all():
            raise ValueError(
                f"Walker action must be finite with shape {self.action_space.shape}"
            )
        action = np.clip(action, -1.0, 1.0)
        # Training-time forced lift: added to the policy's action before
        # latency, exactly where the evaluator's probe adds it.
        action, swing_pulse = self._swing.apply(action)
        # Action latency: buffer the current action and apply the delayed one.
        action = self._latency.delay(action, self.domain_rand.action_latency_steps)
        applied_action = action * sim.action_scale
        if not np.isfinite(applied_action).all():
            raise FloatingPointError("Walker action became non-finite after scaling")
        push_applied = self._pushes.maybe_start(
            self.terrain.push, self.step_count, self._rng, sim.timestep
        )
        self.dynamics.apply_action(
            self.robot_id, applied_action, physicsClientId=self._connection
        )
        # Frame-skip: hold the same command across `frame_skip` physics ticks
        # so the policy operates at ~60 Hz while physics runs at ~240 Hz.
        for _ in range(max(1, sim.frame_skip)):
            if self._pushes.ticks_remaining > 0:
                self._pushes.apply_tick(self.robot_id)
            p.stepSimulation(physicsClientId=self._connection)
        self.step_count += 1

        pos, quat, lin_vel, ang_vel, diverged = self._read_base_state()
        if diverged:
            return self._physics_failure(push_applied, swing_pulse)
        feet = self.sensor.snapshot()
        foot_readings = (
            *feet.slip_speeds,
            *feet.contact_slip_speeds,
            *feet.normal_forces,
            *feet.positions[0],
            *feet.positions[1],
            *feet.tangential_velocities[0],
            *feet.tangential_velocities[1],
        )
        if not np.isfinite(foot_readings).all():
            return self._physics_failure(push_applied, swing_pulse)
        # Score against the schedule the policy saw and expose the next phase.
        expected_stance = self._expected_stance(self._gait_phase)
        self._gait_phase = (
            self._gait_phase + sim.control_timestep / self.gait.cycle_period_s
        ) % 1.0
        self._previous_action = applied_action.astype(np.float32, copy=True)
        obs = self._get_obs(
            pos=pos,
            quat=quat,
            lin_vel=lin_vel,
            ang_vel=ang_vel,
            foot_contacts=feet.foot_contacts,
        )
        if not np.isfinite(obs).all():
            return self._physics_failure(push_applied, swing_pulse)
        self._swing.observe(feet.foot_contacts)
        gait_step = self._gait_tracker.update(
            step=self.step_count,
            contacts=feet.foot_contacts,
            pelvis_x=float(pos[0]),
            foot_slip_speeds=feet.slip_speeds,
            foot_contact_slip_speeds=feet.contact_slip_speeds,
            foot_positions=feet.positions,
            applied_action=applied_action,
        )
        phase_contact_match = 0.5 * sum(
            float(actual == want)
            for actual, want in zip(feet.foot_contacts, expected_stance)
        )
        phase_expects_double_support = all(expected_stance)
        roll, pitch, _ = p.getEulerFromQuaternion(quat)

        # Torso (base, linkIndexA=-1) touching any supporting world surface =
        # the robot has fallen. Checking only plane_id let policies lie prone
        # on raised uneven/obstacle bodies without terminating.
        torso_surface_contacts = feet.torso_contacts
        torso_contact = bool(torso_surface_contacts)
        torso_contact_body = (
            int(torso_surface_contacts[0][2]) if torso_surface_contacts else None
        )
        terminated, truncated = self.termination.check(
            pos[2], self.step_count, torso_contact
        )
        reward_inputs = {
            "lin_vel_x": lin_vel[0],
            "pitch_roll_penalty": abs(roll) + abs(pitch),
            "action": applied_action,
            "alive": not terminated,
            "fell": terminated,
            "gait_step_progress": gait_step.alternating_step_progress,
            "sustained_swing_progress": gait_step.sustained_swing_progress,
            "stance_slip_speed": gait_step.stance_slip_speed,
            # GaitStep.action_delta_l2 is the L2 *norm*; the penalty is on the
            # squared rate, matching the usual ||a_t - a_{t-1}||^2 form.
            "action_rate_l2": gait_step.action_delta_l2**2,
            "swing_clearance": gait_step.swing_clearance_now,
            "touchdown_interval": gait_step.touchdown_interval,
            "touchdown_clearance": gait_step.touchdown_swing_clearance,
            "bilateral_clearance": gait_step.bilateral_swing_clearance,
            "phase_contact_match": phase_contact_match,
            "phase_expects_double_support": phase_expects_double_support,
            "in_flight": gait_step.in_flight,
            "in_double_support": gait_step.in_double_support,
            "contact_duty_imbalance": gait_step.contact_duty_imbalance,
        }
        reward_components = self.reward_fn.components(**reward_inputs)
        reward = self.reward_fn.compute(**reward_inputs)
        abs_tilt = float(abs(roll) + abs(pitch))
        action_l2 = float(applied_action @ applied_action)
        values = (reward, abs_tilt, action_l2, *reward_components.values())
        if not all(map(isfinite, values)):
            return self._physics_failure(push_applied, swing_pulse)
        self._episode_abs_tilt += abs_tilt
        self._episode_action_l2 += action_l2
        for name, value in reward_components.items():
            self._episode_reward_components[name] += value

        termination_reason = self._termination_reason(torso_contact, pos[2], truncated)
        right_foot_contact, left_foot_contact = feet.foot_contacts
        info = {
            "x_position": pos[0],
            "z_position": pos[2],
            "lin_vel_x": lin_vel[0],
            "roll": roll,
            "pitch": pitch,
            "abs_tilt": abs_tilt,
            "action_l2": action_l2,
            "action_scale": sim.action_scale,
            "reward_components": reward_components,
            "torso_contact": torso_contact,
            "torso_contact_body": torso_contact_body,
            "right_foot_contact": right_foot_contact,
            "left_foot_contact": left_foot_contact,
            "right_foot_touchdown": gait_step.right_touchdown,
            "left_foot_touchdown": gait_step.left_touchdown,
            "valid_alternating_touchdown": gait_step.valid_alternating_touchdown,
            "gait_step_progress": gait_step.alternating_step_progress,
            "sustained_swing_progress": gait_step.sustained_swing_progress,
            "stance_slip_speed": gait_step.stance_slip_speed,
            "action_delta_l2": gait_step.action_delta_l2,
            "swing_clearance_now": gait_step.swing_clearance_now,
            "gait_phase": self._gait_phase,
            "phase_contact_match": phase_contact_match,
            "touchdown_interval": gait_step.touchdown_interval,
            "contact_duty_imbalance": gait_step.contact_duty_imbalance,
            "target_velocity": self.reward_fn.target_velocity,
            "velocity_error": self.reward_fn.target_velocity - float(lin_vel[0]),
            "right_foot_tangential_velocity": feet.tangential_velocities[0],
            "left_foot_tangential_velocity": feet.tangential_velocities[1],
            "right_foot_normal_force": feet.normal_forces[0],
            "left_foot_normal_force": feet.normal_forces[1],
            "swing_touchdown_event": (
                {
                    "duration": gait_step.touchdown_swing_duration,
                    "clearance": gait_step.touchdown_swing_clearance,
                    "side": gait_step.touchdown_side,
                    "pelvis_x": float(pos[0]),
                    "foot_lead": gait_step.touchdown_foot_lead,
                    "sustained": gait_step.sustained_swing_touchdown,
                }
                if gait_step.touchdown_swing_duration is not None
                else None
            ),
            "stance_completion_event": (
                {
                    "side": gait_step.stance_completion_side,
                    "pelvis_advance": gait_step.stance_pelvis_advance,
                    "duration": gait_step.stance_duration,
                    "mean_slip_speed": gait_step.stance_mean_slip_speed,
                }
                if gait_step.stance_completion_side is not None
                else None
            ),
            "termination_reason": termination_reason,
            "push_applied": push_applied,
            "swing_pulse": swing_pulse,
            # Which terrain this episode actually ran on. Constant without a
            # mix; with one it is the only way to attribute an episode, since
            # a mixed run's aggregate hides which terrain produced a fall.
            "terrain_preset": self.terrain.preset,
        }
        self._last_valid_obs = obs.copy()
        self._last_valid_info = info.copy()
        if terminated or truncated:
            info["walker_episode"] = self._episode_summary(float(pos[0]), terminated)
        return obs, reward, terminated, truncated, info

    def _physics_failure(self, push_applied, swing_pulse):
        """Terminate with a finite penalty and the last valid observation."""
        penalty = self.reward_fn.fall_penalty
        reward = -float(np.clip(penalty, 0.0, 1e6)) if isfinite(penalty) else -10.0
        components = dict.fromkeys(_REWARD_COMPONENT_NAMES, 0.0)
        components["fall"] = reward
        self._episode_reward_components["fall"] += reward
        # Keep the telemetry contract for diagnostic callers. On the first
        # step, there is reset pose data but no previous contact or gait sample.
        summary = self._episode_summary(self._last_valid_info["x_position"], True)
        info = {
            **dict.fromkeys(STEP_INFO_KEYS, 0.0),
            "right_foot_tangential_velocity": (0.0, 0.0),
            "left_foot_tangential_velocity": (0.0, 0.0),
            "right_foot_contact": False,
            "left_foot_contact": False,
            **self._last_valid_info,
            "target_velocity": self.reward_fn.target_velocity,
            "torso_contact": False,
            "torso_contact_body": None,
            "right_foot_touchdown": False,
            "left_foot_touchdown": False,
            "valid_alternating_touchdown": False,
            "swing_touchdown_event": None,
            "stance_completion_event": None,
            "reward_components": components,
            "termination_reason": "physics_divergence",
            "push_applied": push_applied,
            "swing_pulse": swing_pulse,
            "terrain_preset": self.terrain.preset,
            "walker_episode": {key: value for key, value in summary.items() if isfinite(value)},
        }
        return self._last_valid_obs.copy(), reward, True, False, info

    def _termination_reason(
        self, torso_contact: bool, z: float, truncated: bool
    ) -> str | None:
        if torso_contact:
            return "torso_contact"
        if z < self.termination.min_height:
            return "min_height"
        if z > self.termination.max_height:
            return "max_height"
        if truncated:
            return "time_limit"
        return None

    def _episode_summary(self, x: float, terminated: bool) -> dict[str, float]:
        steps = max(self.step_count, 1)
        return {
            "episode_length": float(self.step_count),
            "forward_displacement": float(x - self._episode_start_x),
            "fall": float(terminated),
            "mean_abs_tilt": self._episode_abs_tilt / steps,
            "mean_action_l2": self._episode_action_l2 / steps,
            "action_scale": self.sim.action_scale,
            **self._gait_tracker.episode_metrics(),
            **{
                f"reward_{name}_mean": total / steps
                for name, total in self._episode_reward_components.items()
            },
        }

    def render(self):
        if self.render_mode == "rgb_array":
            if self.robot_id >= 0:
                pos, _ = p.getBasePositionAndOrientation(
                    self.robot_id, physicsClientId=self._connection
                )
                # Follow robot's actual z so unusual behavior (jumping, falling)
                # stays in frame; clamp low so we never look underground.
                target = [pos[0], pos[1], max(0.35, pos[2] * 0.6)]
            else:
                target = [0.0, 0.0, 0.35]
            view = p.computeViewMatrixFromYawPitchRoll(
                cameraTargetPosition=target,
                distance=2.2,
                yaw=45,
                pitch=-20,
                roll=0,
                upAxisIndex=2,
            )
            proj = p.computeProjectionMatrixFOV(
                fov=60, aspect=640 / 480, nearVal=0.1, farVal=100
            )
            _, _, px, _, _ = p.getCameraImage(
                640,
                480,
                viewMatrix=view,
                projectionMatrix=proj,
                physicsClientId=self._connection,
            )
            img = np.array(px, dtype=np.uint8).reshape(480, 640, 4)
            return img[:, :, :3]
        return None

    # -- live parameters ----------------------------------------------------
    def update_live_params(self, params: dict[str, Any]) -> None:
        """Apply dotted-key parameter overrides to live env state.

        Called by CurriculumCallback and LiveTuningCallback via
        ``VecEnv.env_method("update_live_params", params)``. Which keys exist,
        how each is cast and when it applies (immediately, or at the next
        reset for terrain) is declared on the config types
        (``config.LIVE_PARAM_SET``); this method only dispatches.

        Validate the complete batch before changing simulator or config state.
        The raw ``self.cfg`` dict is updated on success.
        """
        now, at_reset = LIVE_PARAM_SET.split(params)
        targets = {
            "reward": self.reward_fn,
            "termination": self.termination,
            "sim": self.sim,
            "domain_randomization": self.domain_rand,
        }
        updates = {}
        for key, value in now.items():
            section, attr = key.split(".", 1)
            target = targets[section]
            raw = self.cfg.get(section)
            if raw is not None and not isinstance(raw, dict):
                raise ValueError(f"{section} must be a mapping")
            updates[key] = LIVE_PARAM_SET[key].coerce(value, current=getattr(target, attr))

        if (
            "reward.velocity_mode" in updates
            and updates["reward.velocity_mode"] not in VELOCITY_MODES
        ):
            raise ValueError(f"reward.velocity_mode must be one of {sorted(VELOCITY_MODES)}")

        terrain = self._prepare_terrain_update(at_reset) if at_reset else None
        raw_terrain = deepcopy(terrain)
        control_timestep = None
        if {"sim.timestep", "sim.frame_skip"} & updates.keys():
            timestep = updates.get("sim.timestep", self.sim.timestep)
            frame_skip = updates.get("sim.frame_skip", self.sim.frame_skip)
            control_timestep = timestep * max(1, frame_skip)
            if not isfinite(control_timestep) or control_timestep <= 0:
                raise ValueError(
                    "sim.timestep must yield a positive finite control timestep"
                )

        latency = None
        if "domain_randomization.action_latency_steps" in updates:
            steps = updates["domain_randomization.action_latency_steps"]
            if steps < 0:
                raise ValueError(
                    "domain_randomization.action_latency_steps must be non-negative"
                )
            assert self.action_space.shape is not None
            latency = ActionLatency()
            latency.reset(steps, self.action_space.shape)

        self._apply_live_physics(updates)
        for key, value in updates.items():
            section, attr = key.split(".", 1)
            setattr(targets[section], attr, value)
            get_section(self.cfg, section)[attr] = value
        if terrain is not None:
            self._pending_terrain = terrain
            self.cfg["terrain"] = raw_terrain
        if control_timestep is not None:
            self._gait_tracker.set_control_timestep(control_timestep)
        if latency is not None:
            self._latency = latency

    def _apply_live_physics(self, updates: dict[str, Any]) -> None:
        """Apply PyBullet changes before committing the corresponding config."""
        if self.robot_id < 0:
            return  # The first reset builds the world with the committed config.
        cid = self._connection
        change_gravity = "sim.gravity" in updates
        change_timestep = "sim.timestep" in updates
        previous_gravity = None
        if change_gravity and change_timestep:
            settings = p.getPhysicsEngineParameters(physicsClientId=cid)
            previous_gravity = tuple(
                settings[f"gravityAcceleration{axis}"] for axis in "XYZ"
            )
        if change_gravity:
            p.setGravity(0, 0, updates["sim.gravity"], physicsClientId=cid)
        try:
            if change_timestep:
                p.setTimeStep(updates["sim.timestep"], physicsClientId=cid)
        except Exception:
            if previous_gravity is not None:
                p.setGravity(*previous_gravity, physicsClientId=cid)
            raise

    def _prepare_terrain_update(self, updates: dict[str, Any]) -> dict[str, Any]:
        """Build and validate the next-reset terrain without changing state."""
        terrain = deepcopy(
            self._pending_terrain
            if self._pending_terrain is not None
            else self.cfg.get("terrain") or {}
        )
        for key, value in updates.items():
            cast_val = LIVE_PARAM_SET[key].coerce(value)
            set_nested(
                terrain, key.removeprefix("terrain."), deepcopy(cast_val), strict=False
            )
        validate_terrain_config(terrain, live_update=True)
        return terrain

    def close(self) -> None:
        cid = self._connection
        if cid >= 0 and p.isConnected(cid):
            p.disconnect(cid)
        # Client IDs can be reused by a new env after disconnection.
        self._connection = -1
