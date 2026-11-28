from __future__ import annotations

import argparse
import json as _json
import time
from pathlib import Path
from typing import cast

from rl_framework.core.config.config import DEFAULT_CONFIG_DIR


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="RL experiment framework CLI")
    parser.add_argument(
        "command",
        choices=[
            "train",
            "eval",
            "arena-eval",
            "arena-tournament",
            "sweep",
            "multi-seed",
            "render-replay",
            "gui",
            "morph-search",
            "registry",
            "quality-study",
        ],
    )
    parser.add_argument(
        "--config-name",
        default="",
        help="YAML file name without extension (not used by gui, registry, or quality-study)",
    )
    parser.add_argument("--config-dir", default=str(DEFAULT_CONFIG_DIR))
    parser.add_argument("--model-path", default="")
    parser.add_argument(
        "--policy",
        default="",
        help="Path to the policy checkpoint under test (arena-eval).",
    )
    parser.add_argument(
        "--policies",
        default="",
        help="Comma-separated checkpoint paths in arena slot order for N-agent arena-eval.",
    )
    parser.add_argument(
        "--opponent",
        default="random",
        help="Opponent checkpoint path, or 'random' for a random baseline (arena-eval).",
    )
    parser.add_argument(
        "--n-episodes",
        type=int,
        default=100,
        help="Episodes per spawn orientation for arena-eval (default: 100).",
    )
    parser.add_argument(
        "--no-swap-roles",
        action="store_true",
        help="Disable spawn-slot swapping in arena-eval (keeps positional bias).",
    )
    parser.add_argument(
        "--output",
        default="",
        help="Optional path to write the arena-eval result as JSON.",
    )
    parser.add_argument(
        "--checkpoints",
        default="",
        help="Comma-separated checkpoint paths and/or directories for "
        "arena-tournament (each directory contributes its *.zip files).",
    )
    parser.add_argument(
        "--include-random",
        action="store_true",
        help="Add a random-action baseline competitor to the tournament.",
    )
    parser.add_argument(
        "--markdown-out",
        default="",
        help="Optional path to write the arena-tournament report as markdown.",
    )
    parser.add_argument(
        "--replay-opponent",
        default="",
        help="Arena render-replay only: checkpoint path (or 'random') to drive "
        "agent_1. Default mirrors the main policy (shared-policy replay).",
    )
    parser.add_argument(
        "--seeds",
        default="",
        help="Comma-separated seeds for multi-seed runs (e.g. 0,1,2,3,4)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Override the single-run global and environment seed.",
    )
    parser.add_argument(
        "--max-workers",
        type=int,
        default=None,
        help="Parallel worker processes for multi-seed runs (default: cpu_count)",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help=(
            "Preview without changing state (sweep, registry prune, and "
            "quality-study only; other commands reject it)"
        ),
    )
    parser.add_argument(
        "--resume-incomplete",
        action="store_true",
        help="Resume a sweep or quality study from its saved state",
    )
    parser.add_argument(
        "--resume",
        default="",
        help=(
            "Path to a saved PPO model (.zip) to resume training from; "
            "for multi-seed, a path containing {seed}"
        ),
    )
    parser.add_argument(
        "--total-timesteps",
        type=int,
        default=None,
        help="Override training.total_timesteps for this run.",
    )
    parser.add_argument(
        "--device",
        default="",
        help="Override training device for this run: auto | cpu | cuda | cuda:<N> (e.g. cuda:0)",
    )
    parser.add_argument(
        "--trials",
        type=int,
        default=5,
        help="Number of trials for morph-search (default: 5)",
    )
    parser.add_argument(
        "--study",
        default="all",
        choices=[
            "walker",
            "walker-velocity",
            "walker-gait",
            "walker-velocity-ramp",
            "walker-swing-touchdown",
            "walker-slip-recovery",
            "walker-action-memory",
            "arena",
            "algorithms",
            "all",
        ],
        help="Priority-3 quality study to run (default: all).",
    )
    parser.add_argument(
        "--study-step-budget",
        type=int,
        default=None,
        help="Override the per-run study step budget.",
    )
    parser.add_argument(
        "--study-wall-clock-seconds",
        type=float,
        default=900.0,
        help="Per-run wall-clock algorithm budget (default: 900 seconds).",
    )
    parser.add_argument(
        "--study-eval-episodes",
        type=int,
        default=20,
        help="Episodes per deterministic/stochastic or tournament evaluation.",
    )
    parser.add_argument(
        "--study-output-dir",
        default="outputs/quality_studies",
        help="Quality-study state, models, and report directory.",
    )
    parser.add_argument(
        "--study-source-dir",
        default="outputs/walker_stochastic_balance_candidate",
        help="Seed directories containing continuation checkpoints for walker studies.",
    )
    parser.add_argument(
        "--study-approved-variant",
        default="",
        help="Visually reviewed Phase-1 winner approved for gated confirmation.",
    )
    parser.add_argument(
        "--registry-action",
        default="inspect",
        choices=["inspect", "export", "prune"],
        help="registry subcommand: inspect (summary counts), export (full JSON "
        "dump), or prune (delete matching records). Default: inspect.",
    )
    parser.add_argument(
        "--base-dir",
        default="outputs",
        help="Outputs directory holding run_registry.sqlite3 (registry command).",
    )
    parser.add_argument(
        "--prune-target",
        default="analysis-jobs",
        choices=["analysis-jobs", "runs", "artifacts"],
        help="What `registry --registry-action prune` deletes (default: analysis-jobs).",
    )
    parser.add_argument(
        "--status",
        default="",
        help="Comma-separated status filter for registry prune "
        "(e.g. interrupted,failed). Empty matches any status.",
    )
    parser.add_argument(
        "--older-than-days",
        type=float,
        default=None,
        help="Registry prune: only delete records older than this many days.",
    )
    parser.add_argument(
        "--missing-only",
        action="store_true",
        help="Registry artifact prune: only remove index rows for missing files.",
    )
    parser.add_argument(
        "--all",
        dest="prune_all",
        action="store_true",
        help="Allow an unfiltered registry prune. Artifact files are never deleted.",
    )
    parser.add_argument(
        "--host", default="127.0.0.1", help="GUI server host (default: 127.0.0.1)"
    )
    parser.add_argument(
        "--port", type=int, default=5001, help="GUI server port (default: 5001)"
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Write the result as a single JSON line to stdout; suppresses human-readable output. "
        "Useful for scripting and CI pipelines.",
    )
    parser.add_argument(
        "--json-out",
        default="",
        help="Optional path to write JSON result payload. Useful for robust automation without parsing stdout.",
    )
    return parser.parse_args()


def _save_frames_as_gif(frames: list, out_path: Path, fps: int = 30) -> None:
    """Save a list of HxWx3 uint8 numpy arrays as an animated GIF via PIL."""
    from PIL import Image

    if not frames:
        return
    out_path.parent.mkdir(parents=True, exist_ok=True)
    images = [Image.fromarray(f) for f in frames]
    duration_ms = max(int(1000 / max(fps, 1)), 20)
    images[0].save(
        out_path,
        save_all=True,
        append_images=images[1:],
        duration=duration_ms,
        loop=0,
        optimize=False,
    )


def _render_replay(
    cfg: dict, model_path: str, opponent_path: str | None = None
) -> dict:
    """Render a replay and return a result dict with saved path and frame count.

    For arena environments, *model_path* drives ``agent_0``. By default it is
    mirrored into every other slot. Pass a comma-separated *opponent_path* list
    with one checkpoint per remaining slot for an N-agent replay.
    """
    import gymnasium as gym
    import numpy as np
    from gymnasium.wrappers import RecordVideo
    from pettingzoo.utils.env import ParallelEnv
    from stable_baselines3 import PPO
    from stable_baselines3.common.vec_env import DummyVecEnv, VecEnv, VecNormalize

    from rl_framework.core.registry import evaluation_env_config, make_env
    from rl_framework.core.utils.checkpoint import find_vecnormalize_path_for_model

    env_cfg = dict(evaluation_env_config(cfg["environment"], cfg.get("training", {})))
    env_cfg["render_mode"] = "rgb_array"
    env = make_env(env_cfg["type"], env_cfg)
    from rl_framework.core.utils.logging_utils import create_experiment_paths

    paths = create_experiment_paths(
        cfg["output"]["base_dir"],
        cfg["experiment_name"],
        cfg["seed"],
        run_id=cfg["output"].get("run_id"),
    )
    out_dir = paths.videos_dir

    if isinstance(env, ParallelEnv):
        from rl_framework.games.arena.self_play_env_wrapper import load_frozen_policy

        agents = list(env.possible_agents)
        policy_slot = agents[0]
        action_space = env.action_space(policy_slot)
        policy = load_frozen_policy(model_path, action_space)
        opponent_paths = [path for path in (opponent_path or "").split(",") if path]
        if opponent_paths and len(opponent_paths) != len(agents) - 1:
            raise ValueError(
                f"N-agent replay needs {len(agents) - 1} comma-separated opponents, "
                f"got {len(opponent_paths)}"
            )
        actors = {policy_slot: policy}
        for agent, path in zip(agents[1:], opponent_paths):
            actors[agent] = load_frozen_policy(path, action_space)
        for agent in agents[1:]:
            actors.setdefault(agent, policy)
        try:
            frames = []
            observations, _ = env.reset(seed=cfg["seed"])
            while env.agents:
                actions = {}
                for agent, agent_obs in observations.items():
                    actor = actors[agent]
                    action, _ = actor.predict(agent_obs, deterministic=True)
                    actions[agent] = np.asarray(action, dtype=np.float32)
                observations, _, _, _, _ = env.step(actions)
                frame = env.render()
                if frame is not None:
                    frames.append(frame)
            gif_path = out_dir / "replay.gif"
            _save_frames_as_gif(
                frames, gif_path, fps=env.metadata.get("render_fps", 30)
            )
            return {
                "saved_replay": str(gif_path),
                "frames": len(frames),
                "opponent": opponent_paths[0] if opponent_paths else "self",
                "opponents": opponent_paths or ["self"] * (len(agents) - 1),
            }
        finally:
            env.close()

    if not isinstance(env, gym.Env):
        raise ValueError(f"Unsupported env type for replay: {type(env).__name__}")
    wrapped: gym.Env = RecordVideo(
        env, video_folder=str(out_dir), episode_trigger=lambda idx: idx == 0
    )
    vec_env: VecEnv = DummyVecEnv([lambda: wrapped])
    vn_path = find_vecnormalize_path_for_model(model_path)
    if vn_path is not None:
        vec_env = VecNormalize.load(str(vn_path), vec_env)
        vec_env.training = False
        vec_env.norm_reward = False
    model = PPO.load(model_path)
    try:
        vec_env.seed(cfg["seed"])
        vec_obs = cast(np.ndarray | dict[str, np.ndarray], vec_env.reset())
        done = False
        frame_count = 0
        while not done:
            action, _ = model.predict(vec_obs, deterministic=True)
            next_obs, _, dones, _ = vec_env.step(action)
            vec_obs = cast(np.ndarray | dict[str, np.ndarray], next_obs)
            done = bool(dones[0])
            frame_count += 1
        # RecordVideo writes an mp4; find it for the result dict.
        mp4_files = list(out_dir.glob("*.mp4"))
        saved = str(mp4_files[0]) if mp4_files else str(out_dir)
        return {"saved_replay": saved, "frames": frame_count}
    finally:
        vec_env.close()


def _run_registry_command(args: argparse.Namespace) -> dict:
    """Inspect, export, or prune the durable run registry.

    Returns a result dict (also emitted via --json/--json-out by the caller).
    """
    from rl_framework.core.utils.run_registry import RunRegistry

    registry = RunRegistry(args.base_dir)
    statuses = [s.strip() for s in args.status.split(",") if s.strip()] or None
    if args.older_than_days is not None and args.older_than_days < 0:
        raise SystemExit("--older-than-days must be non-negative")
    older_than = (
        None
        if args.older_than_days is None
        else time.time() - args.older_than_days * 86400.0
    )

    if args.registry_action == "inspect":
        result = registry.summary()
        if not args.json:
            print(f"registry={result['path']}")
            print(f"runs={result['runs_total']} by_status={result['runs_by_status']}")
            print(
                f"analysis_jobs={result['analysis_jobs_total']} "
                f"by_status={result['analysis_jobs_by_status']}"
            )
            print(
                f"events={result['run_events_total']} "
                f"tuning={result['tuning_commands_total']} "
                f"artifacts={result['run_artifacts_total']} "
                f"missing_artifacts={result['missing_artifacts_total']}"
            )
        return result

    if args.registry_action == "export":
        result = registry.export()
        if not args.json and not args.json_out:
            counts = {table: len(rows) for table, rows in result.items()}
            print(f"exported rows={counts}")
            print("(pass --json or --json-out to capture the full dump)")
        return result

    # Pruning without a selector is too easy to invoke accidentally because
    # analysis-jobs is the default target. Require an explicit --all opt-in.
    has_filter = bool(statuses or older_than is not None or args.missing_only)
    if not has_filter and not args.prune_all:
        raise SystemExit(
            "registry prune requires --status, --older-than-days, --missing-only, "
            "or explicit --all"
        )
    if args.prune_target != "artifacts" and args.missing_only:
        raise SystemExit("--missing-only is valid only with --prune-target artifacts")
    if args.prune_target == "artifacts" and statuses:
        raise SystemExit("--status is not valid with --prune-target artifacts")

    if args.prune_target == "runs":
        pruned = registry.prune_runs(
            statuses=statuses, older_than=older_than, dry_run=args.dry_run
        )
    elif args.prune_target == "artifacts":
        pruned = registry.prune_artifacts(
            older_than=older_than,
            missing_only=args.missing_only,
            dry_run=args.dry_run,
        )
    else:
        pruned = registry.prune_analysis_jobs(
            statuses=statuses, older_than=older_than, dry_run=args.dry_run
        )
    result = {
        "target": args.prune_target,
        "dry_run": args.dry_run,
        "matched": len(pruned),
        "ids": pruned,
    }
    if not args.json:
        verb = "would prune" if args.dry_run else "pruned"
        print(f"{verb} {len(pruned)} {args.prune_target} record(s)")
        for pruned_id in pruned:
            print(f"  {pruned_id}")
    return result


DRY_RUN_COMMANDS = ("sweep", "registry", "quality-study")


def main() -> None:
    args = _parse_args()

    # Other commands have no preview mode; ignoring the flag would start real
    # training (multi-seed did exactly that on 2026-11-27).
    if args.dry_run and args.command not in DRY_RUN_COMMANDS:
        raise SystemExit(
            f"--dry-run is not supported for '{args.command}'; it is only "
            f"honoured by {', '.join(DRY_RUN_COMMANDS)}"
        )

    if args.command == "gui":
        from rl_framework.gui.app import run_gui

        run_gui(host=args.host, port=args.port)
        return

    if args.command == "registry":
        registry_result = _run_registry_command(args)
        if args.json:
            print(_json.dumps(registry_result))
        if args.json_out:
            out_path = Path(args.json_out)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(_json.dumps(registry_result), encoding="utf-8")
        return

    if args.command == "quality-study":
        from rl_framework.core.training.quality_study import run_quality_study

        quality_seeds = [int(seed) for seed in args.seeds.split(",") if seed.strip()]
        study_result = run_quality_study(
            args.study,
            seeds=quality_seeds or [0, 1, 2],
            config_dir=args.config_dir,
            output_dir=args.study_output_dir,
            step_budget=args.study_step_budget,
            wall_clock_seconds=args.study_wall_clock_seconds,
            eval_episodes=args.study_eval_episodes,
            source_dir=args.study_source_dir,
            approved_variant=args.study_approved_variant or None,
            resume=args.resume_incomplete,
            dry_run=args.dry_run,
        )
        if args.json:
            print(_json.dumps(study_result))
        elif not args.json_out:
            print(_json.dumps(study_result, indent=2))
        if args.json_out:
            out_path = Path(args.json_out)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(_json.dumps(study_result), encoding="utf-8")
        return

    from rl_framework.core.config.config import (
        load_config,
        to_container,
        validate_experiment_config,
    )

    if not args.config_name:
        raise SystemExit(
            "--config-name is required for the '{}' command".format(args.command)
        )

    cfg = load_config(args.config_name, args.config_dir)
    cfg_dict = to_container(cfg)
    if args.seed is not None:
        cfg_dict["seed"] = args.seed
        cfg_dict.setdefault("environment", {})["seed"] = args.seed
    if args.device:
        cfg_dict.setdefault("training", {})["device"] = args.device
    if args.total_timesteps is not None:
        cfg_dict.setdefault("training", {})["total_timesteps"] = args.total_timesteps
    validate_experiment_config(cfg_dict)

    result: dict = {}

    if args.command == "train":
        from rl_framework.core.training.sb3_runner import train

        out = train(cfg_dict, resume_from=args.resume or None)
        result = {"saved_model": str(out)}
        if not args.json:
            print(f"saved_model={out}")

    elif args.command == "eval":
        import yaml
        from rl_framework.core.training.eval_runner import evaluate

        if not args.model_path:
            raise ValueError("--model-path is required for eval")
        metrics = evaluate(cfg_dict, args.model_path)
        result = metrics
        if not args.json:
            print(yaml.dump(metrics, default_flow_style=False))

    elif args.command == "arena-eval":
        from rl_framework.games.arena.arena_eval import run_arena_eval, run_n_agent_eval

        if args.policies:
            result = run_n_agent_eval(
                [path for path in args.policies.split(",") if path],
                cfg_dict,
                n_episodes=args.n_episodes,
                output_path=args.output or None,
            )
        elif not args.policy:
            raise ValueError("--policy is required for arena-eval")
        else:
            result = run_arena_eval(
                args.policy,
                args.opponent,
                cfg_dict,
                n_episodes=args.n_episodes,
                swap_roles=not args.no_swap_roles,
                output_path=args.output or None,
            )
        if not args.json:
            if args.policies:
                print(
                    f"agent_win_rates={result['agent_win_rates']} n_episodes={result['n_episodes']}"
                )
            else:
                print(
                    f"policy_win_rate={result['policy_win_rate']:.3f}  "
                    f"opponent_win_rate={result['opponent_win_rate']:.3f}  "
                    f"draw_rate={result['draw_rate']:.3f}  "
                    f"timeout_rate={result['timeout_rate']:.3f}  "
                    f"n_episodes={result['n_episodes']}"
                )

    elif args.command == "arena-tournament":
        from rl_framework.games.arena.arena_tournament import run_tournament

        checkpoints = [c for c in args.checkpoints.split(",") if c.strip()]
        if not checkpoints and not args.include_random:
            raise ValueError(
                "arena-tournament needs --checkpoints (and/or --include-random)"
            )
        result = run_tournament(
            checkpoints,
            cfg_dict,
            n_episodes=args.n_episodes,
            swap_roles=not args.no_swap_roles,
            include_random=args.include_random,
            output_path=args.output or None,
            markdown_path=args.markdown_out or None,
        )
        if not args.json:
            print(f"Tournament: {len(result['competitors'])} competitors")
            print(f"{'Rank':>4}  {'Elo':>6}  {'W-L-D':>10}  Competitor")
            for s in result["standings"]:
                wld = f"{s['wins']}-{s['losses']}-{s['draws']}"
                print(f"{s['rank']:>4}  {s['elo']:>6.0f}  {wld:>10}  {s['competitor']}")

    elif args.command == "sweep":
        from rl_framework.core.training.sweep import run_sweep

        planned = run_sweep(
            cfg_dict, dry_run=args.dry_run, resume=args.resume_incomplete
        )
        result = {
            "planned_runs": len(planned),
            "dry_run": args.dry_run,
            "resume_incomplete": args.resume_incomplete,
        }
        if not args.json:
            print(f"planned_runs={len(planned)} dry_run={args.dry_run}")

    elif args.command == "multi-seed":
        from rl_framework.core.training.multi_seed_runner import run_multi_seed

        multi_seed_values = (
            [int(seed) for seed in args.seeds.split(",")] if args.seeds else None
        )
        agg = run_multi_seed(
            cfg_dict,
            seeds=multi_seed_values,
            max_workers=args.max_workers,
            resume_template=args.resume or None,
        )
        result = agg
        if not args.json:
            print(
                f"mean={agg['mean_return_mean']:.4f}  std={agg['mean_return_std']:.4f}"
            )

    elif args.command == "render-replay":
        if not args.model_path:
            raise ValueError("--model-path is required for render-replay")
        result = _render_replay(
            cfg_dict, args.model_path, opponent_path=args.replay_opponent or None
        )
        if not args.json:
            print(f"saved_replay={result['saved_replay']}  frames={result['frames']}")

    elif args.command == "morph-search":
        from rl_framework.games.arena.morphology_search import run_morphology_search

        result = run_morphology_search(
            cfg_dict, trials=args.trials, seed=cfg_dict["seed"]
        )
        if not args.json:
            print(
                f"best_trial={result['best_trial']}  "
                f"best_score={result['best_score']:.4f}  "
                f"best_params={result['best_params']}"
            )

    if args.json:
        print(_json.dumps(result))
    if args.json_out:
        out_path = Path(args.json_out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(_json.dumps(result), encoding="utf-8")


if __name__ == "__main__":
    main()
