"""Regression tests for live updates, physics clients, and seeded rollouts."""

from copy import deepcopy

import numpy as np
import pybullet as p
import pytest

from rl_framework.core.registry import make_env


@pytest.mark.parametrize(
    ("invalid", "message"),
    [
        ({"sim.timestep": "invalid"}, "sim.timestep"),
        ({"sim.timestep": 0}, "positive finite control timestep"),
        ({"sim.timestep": float("nan")}, "must be finite"),
        ({"reward.velocity_mode": "invalid"}, "reward.velocity_mode"),
        ({"domain_randomization.mass_scale_range": [1.1, 0.9]}, "ordered"),
        ({"terrain.push_recovery.duration_s": 0}, "duration_s must be positive"),
        ({"terrain.mix": [{"weight": float("nan")}]}, "weights must be finite"),
        (
            {"terrain.mix": [{"preset": "obstacles", "obstacle_spacing": 0.4}]},
            "obstacle_spacing must exceed",
        ),
    ],
)
def test_walker_rejects_entire_live_batch(invalid, message) -> None:
    cfg = {"type": "walker_bullet", "domain_randomization": {"action_latency_steps": 1}}
    env = make_env("walker_bullet", cfg)
    try:
        env.reset(seed=5)
        env.update_live_params({"terrain.height": 0.08})
        action = np.full(10, 0.25, dtype=np.float32)
        env.step(action)
        original_cfg = deepcopy(cfg)
        original_sim = deepcopy(env.sim)
        original_reward = deepcopy(env.reward_fn)
        original_domain = deepcopy(env.domain_rand)
        original_timing = env._gait_tracker.control_timestep
        original_pending = deepcopy(env._pending_terrain)
        original_physics = p.getPhysicsEngineParameters(physicsClientId=env._connection)

        with pytest.raises(ValueError, match=message):
            env.update_live_params(
                {
                    "sim.gravity": -2.0,
                    "reward.alive_bonus": 4.0,
                    "domain_randomization.action_latency_steps": 3,
                    "terrain.preset": "uneven",
                    **invalid,
                }
            )

        assert cfg == original_cfg
        assert env.sim == original_sim
        assert env.reward_fn == original_reward
        assert env.domain_rand == original_domain
        assert env._gait_tracker.control_timestep == original_timing
        assert env._pending_terrain == original_pending
        assert (
            p.getPhysicsEngineParameters(physicsClientId=env._connection)
            == original_physics
        )
        # A rejected batch must leave the queued action available to the next step.
        _, _, _, _, info = env.step(np.zeros(10, dtype=np.float32))
        assert info["action_l2"] == pytest.approx(float(action @ action))
    finally:
        env.close()


def test_walker_restores_gravity_when_pybullet_rejects_timestep(monkeypatch) -> None:
    cfg = {"type": "walker_bullet"}
    env = make_env("walker_bullet", cfg)
    try:
        env.reset(seed=11)
        original_cfg = deepcopy(cfg)
        original_sim = deepcopy(env.sim)
        p.setGravity(0.1, 0.2, -7.0, physicsClientId=env._connection)
        original_physics = p.getPhysicsEngineParameters(physicsClientId=env._connection)

        def reject_timestep(*args, **kwargs):
            raise p.error("test timestep failure")

        monkeypatch.setattr(p, "setTimeStep", reject_timestep)
        with pytest.raises(p.error, match="test timestep failure"):
            env.update_live_params(
                {"sim.gravity": -2.0, "sim.timestep": 0.01, "terrain.preset": "uneven"}
            )
        assert cfg == original_cfg
        assert env.sim == original_sim
        assert env._pending_terrain is None
        assert (
            p.getPhysicsEngineParameters(physicsClientId=env._connection)
            == original_physics
        )
    finally:
        env.close()


def test_walker_successful_batch_applies_terrain_at_reset_and_latency_now() -> None:
    env = make_env("walker_bullet", {"type": "walker_bullet"})
    try:
        env.reset(seed=13)
        env.update_live_params(
            {
                "sim.timestep": 0.005,
                "domain_randomization.action_latency_steps": 2,
                "terrain.preset": "uneven",
            }
        )
        assert env._gait_tracker.control_timestep == pytest.approx(0.02)
        assert env.terrain.preset == "flat"
        action = np.full(10, 0.25, dtype=np.float32)
        applied = [env.step(action)[4]["action_l2"] for _ in range(3)]
        assert applied == pytest.approx([0.0, 0.0, float(action @ action)])
        env.reset(seed=13)
        assert env.terrain.preset == "uneven"
    finally:
        env.close()


@pytest.mark.parametrize(
    "invalid",
    [
        {"resources.food_count": "invalid"},
        {"sim.arena_half_extent": 0},
        {"reward.approach_weight": float("inf")},
    ],
)
def test_arena_rejects_entire_live_batch(invalid) -> None:
    cfg = {"type": "organism_arena_parallel"}
    env = make_env("organism_arena_parallel", cfg)
    try:
        original_cfg = deepcopy(cfg)
        original_rules = deepcopy(env.rules)
        original_reward = deepcopy(env.reward_rules)
        original_bounds = env.bounds
        with pytest.raises(ValueError, match=next(iter(invalid))):
            env.update_live_params(
                {
                    "battle_rules.cooldown_steps": 8,
                    "morphology.base_size": 1.4,
                    "reward.damage_scale": 0.25,
                    **invalid,
                }
            )
        assert cfg == original_cfg
        assert env.rules == original_rules
        assert env.reward_rules == original_reward
        assert env._damage_scale == original_reward.damage_scale
        assert env.morphology == original_cfg["morphology"]
        assert env.bounds == original_bounds
    finally:
        env.close()


def test_walker_can_build_world_after_other_client_closes() -> None:
    first = make_env("walker_bullet", {"type": "walker_bullet"})
    second = make_env("walker_bullet", {"type": "walker_bullet"})
    try:
        first.close()
        obs, _ = second.reset(seed=7)
        assert np.isfinite(obs).all()
        _, reward, _, _, _ = second.step(np.zeros(10))
        assert np.isfinite(reward)
    finally:
        first.close()
        second.close()


def test_walker_client_settings_and_close_are_isolated() -> None:
    first = make_env("walker_bullet", {"type": "walker_bullet"})
    second = make_env("walker_bullet", {"type": "walker_bullet"})
    try:
        first.reset(seed=11)
        second.reset(seed=11)
        first_id = first._connection
        first_settings = p.getPhysicsEngineParameters(physicsClientId=first_id)
        second.update_live_params({"sim.gravity": -2.0, "sim.timestep": 0.01})
        assert p.getPhysicsEngineParameters(physicsClientId=first_id) == first_settings
        second_settings = p.getPhysicsEngineParameters(
            physicsClientId=second._connection
        )
        assert second_settings["gravityAccelerationZ"] == -2.0
        assert second_settings["fixedTimeStep"] == pytest.approx(0.01)
        first.close()
        replacement = make_env("walker_bullet", {"type": "walker_bullet"})
        try:
            assert replacement._connection == first_id
            first.close()
            assert p.isConnected(physicsClientId=first_id)
            replacement.reset(seed=11)
        finally:
            replacement.close()
    finally:
        first.close()
        second.close()


@pytest.mark.parametrize(
    "cfg",
    [
        {
            "type": "walker_bullet",
            "termination": {"max_steps": 20},
            "terrain": {
                "mix": [
                    {"preset": "uneven", "height": 0.06},
                    {"preset": "obstacles", "obstacle_height": 0.06},
                    {
                        "preset": "push_recovery",
                        "push_recovery": {"interval_steps": 4, "force": 40.0},
                    },
                ],
            },
            "domain_randomization": {
                "mass_scale_range": [0.9, 1.1],
                "friction_range": [0.8, 1.2],
                "sensor_noise_std": 0.01,
                "action_latency_steps": 2,
            },
        },
        {
            "type": "organism_arena_parallel",
            "num_agents": 3,
            "battle_rules": {"max_steps": 20},
            "resources": {"food_count": 3, "food_respawn_steps": 4},
            "reward": {"approach_weight": 0.1},
        },
    ],
    ids=["walker", "arena"],
)
def test_seeded_replay_matches_across_clients_and_reused_envs(cfg) -> None:
    kind = cfg["type"]
    first = make_env(kind, deepcopy(cfg))
    second = make_env(kind, deepcopy(cfg))

    def replay(env, seed):
        records = []
        walker_actions = np.random.default_rng(73).uniform(-0.3, 0.3, (4, 20, 10))
        for episode, actions in enumerate(walker_actions):
            records.append(env.reset(seed=seed if episode == 0 else None))
            for action in actions:
                if kind == "walker_bullet":
                    transition = env.step(action)
                    done = transition[2] or transition[3]
                else:
                    transition = env.step(
                        {
                            agent: env.action_space(agent).sample()
                            for agent in env.agents
                        }
                    )
                    done = not env.agents
                records.append(transition)
                if done:
                    break
            assert done
        return records

    try:
        reference = replay(first, seed=31)
        np.testing.assert_equal(replay(second, seed=31), reference)
        replay(first, seed=38)
        np.testing.assert_equal(replay(first, seed=31), reference)
        different = replay(second, seed=38)
        if kind == "walker_bullet":
            assert not np.array_equal(different[0][0], reference[0][0])
            presets = {
                record[4]["terrain_preset"] for record in reference if len(record) == 5
            }
            assert presets == {"obstacles", "push_recovery", "uneven"}
        else:
            assert not np.array_equal(
                different[0][0]["agent_0"], reference[0][0]["agent_0"]
            )
    finally:
        first.close()
        second.close()


def test_walker_only_rebuilds_world_at_explicit_seed_boundaries(monkeypatch) -> None:
    env = make_env("walker_bullet", {"type": "walker_bullet"})
    calls = []
    reset_simulation = p.resetSimulation

    def record_reset(*, physicsClientId):
        calls.append(physicsClientId)
        return reset_simulation(physicsClientId=physicsClientId)

    monkeypatch.setattr(p, "resetSimulation", record_reset)
    try:
        env.reset(seed=11)
        env.reset()
        env.reset()
        assert calls == [env._connection]
        env.reset(seed=11)
        assert calls == [env._connection, env._connection]
    finally:
        env.close()


def test_arena_equal_distance_target_ignores_candidate_iteration_order() -> None:
    class ReversedCandidates(set):
        def __iter__(self):
            return iter(sorted(super().__iter__(), reverse=True))

    env = make_env(
        "organism_arena_parallel", {"type": "organism_arena_parallel", "num_agents": 3}
    )
    try:
        env.reset(seed=7)
        for agent, x in zip(env.agents, (0.0, -0.2, 0.2)):
            env.state[agent]["pos"][:] = (x, 0.0)
        candidates = ReversedCandidates(env.agents)
        assert env._nearest_opponent("agent_0", candidates)[0] == "agent_1"
    finally:
        env.close()
