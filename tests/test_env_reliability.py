"""Regression tests for arena updates and deterministic targeting."""

from copy import deepcopy

import pytest

from rl_framework.core.registry import make_env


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
