"""Perturbations: lateral pushes, swing-leg lifts, domain randomisation, latency."""

from __future__ import annotations

from collections import deque

import numpy as np
import pybullet as p

from rl_framework.physics.locomotion.config import (
    DomainRandomizationConfig,
    SwingPerturbationConfig,
)
from rl_framework.physics.locomotion.robot import FRICTION_LINK_IDS
from rl_framework.physics.locomotion.terrain import PushSpec


class PushController:
    """Schedules and applies lateral pushes at the torso COM."""

    def __init__(self, connection: int):
        self._connection = connection
        self.ticks_remaining = 0
        self.vector = (0.0, 0.0, 0.0)

    def reset(self) -> None:
        self.ticks_remaining = 0

    def maybe_start(
        self,
        spec: PushSpec,
        step_count: int,
        rng: np.random.Generator,
        sim_timestep: float,
    ) -> bool:
        """Begin a push if this step is on schedule. Returns True if started."""
        if not (
            spec.force > 0.0
            and step_count >= spec.start_step
            and spec.interval_steps > 0
            and step_count % spec.interval_steps == 0
        ):
            return False
        direction = -1.0 if rng.integers(0, 2) else 1.0
        self.vector = (0.0, direction * spec.force, 0.0)
        self.ticks_remaining = max(1, int(round(spec.duration_s / sim_timestep)))
        return True

    def apply_tick(self, robot_id: int) -> None:
        """Apply one physics tick of the active push at the torso's COM.

        With ``WORLD_FRAME`` the position argument is a world coordinate. It
        used to be the world origin, so the push was a yaw torque whose lever
        arm was the distance walked: 1.2 rad/s at 2 m, 11.4 rad/s at 10 m,
        on a robot with no yaw actuator. Applying it at the current COM makes
        it a pure lateral push wherever the robot is.
        """
        com, _ = p.getBasePositionAndOrientation(
            robot_id, physicsClientId=self._connection
        )
        p.applyExternalForce(
            robot_id,
            -1,
            list(self.vector),
            list(com),
            p.WORLD_FRAME,
            physicsClientId=self._connection,
        )
        self.ticks_remaining -= 1


# Action indices (hip, knee) per leg, right then left, and the per-unit-dose
# direction. These are the forced-lift probe's (scripts/walker_forced_lift.py):
# at this ratio the foot rises with little fore-aft shift.
SWING_LEG_JOINTS = ((0, 1), (3, 4))
SWING_LIFT_DIRECTION = (-0.6, 1.0)


class SwingPerturber:
    """Adds forced-lift pulses to a leg's action after its raw lift-off.

    Mirrors the evaluator's probe step for step. Contacts are the previous
    step's; a leg's pulse covers its first ``pulse_steps`` airborne steps after
    a contact-to-air transition, and whether a lift-off gets a pulse (and its
    dose) is drawn at the transition. Contacts start as both down at reset.
    """

    def __init__(self, cfg: SwingPerturbationConfig, seed: int):
        self.cfg = cfg
        self._rng = self._make_rng(seed)
        self.reset()

    @staticmethod
    def _make_rng(seed: int) -> np.random.Generator:
        # Dedicated stream: drawing from the env RNG would shift terrain,
        # push and noise draws relative to an unperturbed run.
        return np.random.default_rng([int(seed), 0x5717])

    def reseed(self, seed: int) -> None:
        self._rng = self._make_rng(seed)

    def reset(self) -> None:
        self._contact = [True, True]
        self._since_liftoff = [self.cfg.pulse_steps, self.cfg.pulse_steps]
        self._dose = [0.0, 0.0]
        self.pulses_started = 0

    def apply(self, action: np.ndarray) -> tuple[np.ndarray, bool]:
        """Return the perturbed, re-clipped action and whether a pulse acted."""
        if not self.cfg.enabled:
            return action, False
        out = action
        active = False
        for leg, (hip, knee) in enumerate(SWING_LEG_JOINTS):
            if (
                not self._contact[leg]
                and self._since_liftoff[leg] < self.cfg.pulse_steps
                and self._dose[leg] > 0.0
            ):
                if not active:
                    out = action.copy()
                    active = True
                out[hip] += self._dose[leg] * SWING_LIFT_DIRECTION[0]
                out[knee] += self._dose[leg] * SWING_LIFT_DIRECTION[1]
        if active:
            out = np.clip(out, -1.0, 1.0)
        return out, active

    def observe(self, contacts: tuple[bool, bool]) -> None:
        """Advance lift-off bookkeeping with this step's foot contacts."""
        if not self.cfg.enabled:
            return
        for leg in (0, 1):
            now = bool(contacts[leg])
            if self._contact[leg] and not now:
                self._since_liftoff[leg] = 0
                low, high = self.cfg.dose_range
                if self._rng.random() < self.cfg.probability:
                    self._dose[leg] = float(self._rng.uniform(low, high))
                    self.pulses_started += 1
                else:
                    self._dose[leg] = 0.0
            elif not now:
                self._since_liftoff[leg] += 1
            self._contact[leg] = now


def without_training_perturbations(env_cfg: dict) -> dict:
    """Evaluation envs score the policy, not the training perturbation."""
    if not env_cfg.get("swing_perturbation"):
        return env_cfg
    return {k: v for k, v in env_cfg.items() if k != "swing_perturbation"}


class DomainRandomizer:
    """Per-episode mass and friction scaling.

    The *scales* (not absolute values) are exposed in the observation as
    dimensionless multipliers centred on 1.0; without that, randomisation
    looks like pure noise to the agent and hurts training.
    """

    def __init__(self, connection: int):
        self._connection = connection
        self.mass_scale = 1.0
        self.friction_scale = 1.0

    def apply(
        self,
        cfg: DomainRandomizationConfig,
        rng: np.random.Generator,
        robot_id: int,
        nominal_masses: dict[int, float],
        base_friction: float,
    ) -> None:
        mass_rng, fric_rng = cfg.mass_scale_range, cfg.friction_range
        self.mass_scale = float(rng.uniform(mass_rng[0], mass_rng[1]))
        self.friction_scale = float(rng.uniform(fric_rng[0], fric_rng[1]))
        friction = base_friction * self.friction_scale
        for link_id, nominal_mass in nominal_masses.items():
            p.changeDynamics(
                robot_id,
                link_id,
                mass=nominal_mass * self.mass_scale,
                physicsClientId=self._connection,
            )
        for link_id in FRICTION_LINK_IDS:
            p.changeDynamics(
                robot_id,
                link_id,
                lateralFriction=friction,
                physicsClientId=self._connection,
            )


class ActionLatency:
    """Delays actions by ``steps`` agent steps (zero-filled while warming up)."""

    def __init__(self) -> None:
        self._buffer: deque[np.ndarray] = deque()

    def clear(self) -> None:
        self._buffer.clear()

    def reset(self, steps: int, action_shape: tuple[int, ...]) -> None:
        self._buffer.clear()
        noop = np.zeros(action_shape, dtype=np.float32)
        for _ in range(steps):
            self._buffer.append(noop)

    def delay(self, action: np.ndarray, steps: int) -> np.ndarray:
        if steps <= 0:
            return action
        self._buffer.append(action)
        return self._buffer.popleft()
