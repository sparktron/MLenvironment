"""Score matched Phase 3 protocol 2 reports against the Phase 4 gates."""

from __future__ import annotations

import argparse
from copy import deepcopy
import gzip
import hashlib
import json
from math import isfinite
from pathlib import Path
from statistics import mean
from typing import Any

from phase3_robustness import EPISODE_STEPS, RECOVERY_WINDOW, WALKER_PROTOCOLS

from rl_framework.physics.locomotion.config import SimConfig

GATE_VERSION = 1
PROTOCOL = 2
INCUMBENT = "v23"
TRAINING_SEED_COUNT = 5
EPISODES_PER_SEED = 8
MIN_OBSTACLE_DISTANCE_WINS = 4
MIN_PUSH_SURVIVORS = 4
PUSH_CASE = "push_strong"
OBSTACLE_CASES = tuple(
    name
    for name, spec in WALKER_PROTOCOLS[PROTOCOL].items()
    if spec["preset"] == "obstacles"
)


def _matched_panel(seeds: list[int], count: int) -> bool:
    return (
        len(seeds) == count
        and all(type(seed) is int for seed in seeds)
        and len(set(seeds)) == count
    )


def _summarize_report(
    report: dict[str, Any], evaluation_seeds: list[int], name: str
) -> dict[str, Any]:
    def case_rows(scenario: str) -> list[dict[str, Any]]:
        rows = report["walker"][scenario]["checkpoint"]["rows"]
        if [row["seed"] for row in rows] != evaluation_seeds:
            raise ValueError(f"{name} has an unmatched evaluation panel in {scenario}")
        return rows

    obstacle_distances = []
    obstacle_passes = {}
    for scenario in OBSTACLE_CASES:
        rows = case_rows(scenario)
        distances = [row["forward_displacement_m"] for row in rows]
        passes = [row["walking_screen_passed"] for row in rows]
        if not all(
            type(distance) in (int, float) and isfinite(distance)
            for distance in distances
        ) or not all(type(passed) is bool for passed in passes):
            raise ValueError(f"{name} has invalid obstacle results in {scenario}")
        obstacle_distances.append(mean(distances))
        obstacle_passes[scenario] = sum(passes)

    push = [row["push"] for row in case_rows(PUSH_CASE)]
    window = [item["survived_window"] for item in push]
    if any(value is not None and type(value) is not bool for value in window):
        raise ValueError(f"{name} has invalid push survival values")
    if any(
        survived is True and item["push_step"] is None
        for survived, item in zip(window, push, strict=True)
    ):
        raise ValueError(f"{name} reports survival without push exposure")
    return {
        "mean_obstacle_distance_m": mean(obstacle_distances),
        "obstacle_passes": sum(obstacle_passes.values()),
        "obstacle_passes_by_case": obstacle_passes,
        "push_exposed": sum(item["push_step"] is not None for item in push),
        "push_survivors": sum(value is True for value in window),
    }


def score(reports_dir: Path, incumbent: str = INCUMBENT) -> dict[str, Any]:
    """Apply the same obstacle and push checks to each checkpoint family."""
    plan_bytes = (reports_dir / "run_plan.json").read_bytes()
    plan = json.loads(plan_bytes)
    training_seeds = plan["training_seeds"]
    evaluation_seeds = plan["evaluation_seeds"]
    terrains = WALKER_PROTOCOLS[PROTOCOL]
    if (
        plan["benchmark_protocol"] != PROTOCOL
        or plan["terrain_cases"] != terrains
        or plan["max_episode_steps"] != EPISODE_STEPS
    ):
        raise ValueError("Phase 4 requires the fixed Phase 3 protocol 2 conditions")
    if not _matched_panel(training_seeds, TRAINING_SEED_COUNT) or not _matched_panel(
        evaluation_seeds, EPISODES_PER_SEED
    ):
        raise ValueError(
            "Expected five unique training seeds and eight unique evaluation seeds"
        )
    configs = plan["configs"]
    if incumbent not in configs:
        raise ValueError(f"Incumbent {incumbent!r} is missing from the run plan")
    reference_env = configs[incumbent]["evaluation_environment_before_case_override"]
    if any(
        config["evaluation_environment_before_case_override"] != reference_env
        for config in configs.values()
    ):
        raise ValueError("Expected matching evaluation environments across families")
    sim = SimConfig.from_dict(deepcopy(reference_env.get("sim") or {}))

    observed = {family: {} for family in configs}
    hashes = {}
    for run in plan["runs"]:
        family = run["policy"]
        seed = run["training_seed"]
        name = f"{family}_seed{seed}.json.gz"
        if (
            family not in observed
            or seed not in training_seeds
            or seed in observed[family]
        ):
            raise ValueError(f"Unexpected or repeated checkpoint {name}")
        payload = (reports_dir / name).read_bytes()
        report = json.loads(gzip.decompress(payload))
        registered = run["registered_hashes"]
        if report["provenance"] != {
            "model_sha256": registered["checkpoint_sha256"],
            "normalizer_sha256": registered["normalizer_sha256"],
        }:
            raise ValueError(
                f"{name} does not match the checkpoint and normalizer hashes"
            )
        if (
            report["protocol_version"] != PROTOCOL
            or report["walker_terrains"] != terrains
            or report["seeds"] != evaluation_seeds
            or report["episode_steps"] != EPISODE_STEPS
            or report["control_timestep_s"] != sim.control_timestep
            or report["recovery_protocol"]["window_steps"] != RECOVERY_WINDOW
        ):
            raise ValueError(f"{name} does not match the registered evaluation panel")
        observed[family][seed] = _summarize_report(report, evaluation_seeds, name)
        hashes[name] = hashlib.sha256(payload).hexdigest()

    if any(set(seeds) != set(training_seeds) for seeds in observed.values()):
        raise ValueError("Every family must include all five matched training seeds")
    reference = observed[incumbent]
    reference_passes = sum(row["obstacle_passes"] for row in reference.values())
    families = {}
    for family, seeds in observed.items():
        paired = {}
        for seed in training_seeds:
            row = seeds[seed]
            base = reference[seed]
            paired[seed] = {
                **row,
                "obstacle_distance_delta_m": row["mean_obstacle_distance_m"]
                - base["mean_obstacle_distance_m"],
                "push_survivor_delta": row["push_survivors"] - base["push_survivors"],
            }

        wins = sum(row["obstacle_distance_delta_m"] > 0 for row in paired.values())
        passes = sum(row["obstacle_passes"] for row in paired.values())
        below_floor = [
            seed
            for seed, row in paired.items()
            if row["push_survivors"] < MIN_PUSH_SURVIVORS
        ]
        push_regressions = [
            seed for seed, row in paired.items() if row["push_survivor_delta"] < 0
        ]
        obstacle_passed = (
            wins >= MIN_OBSTACLE_DISTANCE_WINS and passes >= reference_passes
        )
        push_passed = not below_floor and not push_regressions
        families[family] = {
            "obstacles": {
                "training_seed_distance_wins": wins,
                "walking_screen_passes": passes,
                "incumbent_walking_screen_passes": reference_passes,
                "passed": obstacle_passed,
            },
            "push_450_n": {
                "survivors": sum(row["push_survivors"] for row in paired.values()),
                "training_seeds_below_floor": below_floor,
                "training_seeds_below_incumbent": push_regressions,
                "passed": push_passed,
            },
            "passes_both_gates": obstacle_passed and push_passed,
            "by_training_seed": paired,
        }

    return {
        "gate_version": GATE_VERSION,
        "benchmark_protocol": PROTOCOL,
        "benchmark_code_commit": plan["code_commit"],
        "run_plan_sha256": hashlib.sha256(plan_bytes).hexdigest(),
        "report_sha256": hashes,
        "incumbent": incumbent,
        "training_seeds": training_seeds,
        "evaluation_seeds": evaluation_seeds,
        "thresholds": {
            "obstacles_min_training_seed_distance_wins": MIN_OBSTACLE_DISTANCE_WINS,
            "obstacles_max_loss_in_pooled_passes_vs_incumbent": 0,
            "push_min_survivors_per_training_seed": MIN_PUSH_SURVIVORS,
            "push_survival_window_steps": RECOVERY_WINDOW,
            "push_max_loss_per_training_seed_vs_incumbent": 0,
        },
        "families": families,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reports", required=True, type=Path)
    parser.add_argument("--incumbent", default=INCUMBENT)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    result = score(args.reports, args.incumbent)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
