"""Evaluate an ACP stage-2 (zero-shot) or stage-3 checkpoint on the mixed reference + procedural goal-reaching task.

Reports:
- Reference-env success rate (phase 0.0 -> >= 0.9, no failure termination).
- Goal-env success rate overall and per procedural terrain type.
- Mean min_qualifying_dist and termination breakdown (``goal_inverted``, ``goal_upper_body_contact``,
  ``goal_out_of_bounds``, ``goal_time_out``).

Reads ``goal_cmd.finished_reached``, ``goal_cmd.finished_min_qualifying_dist``, and ``env.finished_reference_phase``
after ``env.step()`` (which ``HindsightLabelingEnv._reset_idx`` populates after counting the final step, before
auto-reset clears the live episode buffers).

Usage (inside the container)::

    isaaclab -p scripts/acp/eval_stage3.py \
        --task Instinct-ACP-Finetune-G1-v0 \
        --load_run <run_dir> --checkpoint model_10000.pt \
        --num_envs 256 --num_episodes 200 --level 0 --viz none
"""

from __future__ import annotations

import math
import os
import torch
from collections import defaultdict


def assign_eval_terrains(
    terrain_type: torch.Tensor,
    terrain_level: torch.Tensor,
    goal_mask: torch.Tensor,
    num_types: int,
    num_levels: int,
    level: int,
) -> None:
    """Assign procedural terrain types and levels to goal envs without ``gcd(num_types, num_levels)`` aliasing.

    Under ``level < 0``, covers the ``num_types x num_levels`` grid in row-major order so every ``(type, level)``
    pair is represented evenly instead of aliasing even types with even levels when ``gcd(12, 10) = 2``.
    """
    goal_ids = goal_mask.nonzero().squeeze(-1)
    if goal_ids.numel() == 0:
        return
    idx = torch.arange(goal_ids.numel(), dtype=torch.long, device=terrain_type.device)
    terrain_type[goal_ids] = idx % num_types
    if level >= 0:
        terrain_level.fill_(level)
    else:
        terrain_level[goal_ids] = (idx // num_types) % num_levels


def disable_eval_randomization(env_cfg) -> None:
    """Disable observation corruption, domain randomization, and reset pose/joint noise for deterministic eval."""
    env_cfg.curriculum = None
    env_cfg.events.physics_material = None
    env_cfg.events.add_joint_default_pos = None
    env_cfg.events.base_com = None
    if getattr(env_cfg.events, "push_robot", None) is not None:
        env_cfg.events.push_robot = None
    if getattr(env_cfg.events, "reset_robot", None) is not None:
        env_cfg.events.reset_robot.params["randomize_pose_range"] = {"x": (0.0, 0.0), "y": (0.0, 0.0), "z": (0.0, 0.0)}
        env_cfg.events.reset_robot.params["randomize_joint_pos_range"] = (0.0, 0.0)
    if getattr(env_cfg.events, "reset_goal", None) is not None:
        env_cfg.events.reset_goal.params["pos_z_range"] = (0.0, 0.0)
        env_cfg.events.reset_goal.params["yaw_range"] = (0.0, 0.0)
        env_cfg.events.reset_goal.params["joint_pos_range"] = (0.0, 0.0)
    env_cfg.observations.policy.enable_corruption = False
    if getattr(env_cfg.observations, "planner", None) is not None:
        env_cfg.observations.planner.enable_corruption = False


def compute_env_episode_quotas(
    goal_mask: torch.Tensor,
    num_episodes: int,
    episodes_per_env: int | None = None,
) -> torch.Tensor:
    """Fixed episode quota per env to prevent fast-failure survivor bias in evaluation statistics."""
    num_envs = int(goal_mask.numel())
    num_goal = int(goal_mask.sum().item())
    num_ref = num_envs - num_goal
    quotas = torch.zeros(num_envs, dtype=torch.long)
    if episodes_per_env is not None:
        quotas.fill_(max(1, int(episodes_per_env)))
        return quotas
    if num_goal > 0:
        goal_q = max(1, math.ceil(num_episodes / num_goal))
        quotas[goal_mask.cpu()] = goal_q
    if num_ref > 0:
        ref_q = max(1, math.ceil(max(1, num_episodes // 2) / num_ref))
        quotas[~goal_mask.cpu()] = ref_q
    return quotas


def _build_parser():
    from instinctlab.utils import instinct_rl_cli as cli

    parser = cli.build_play_parser()
    parser.set_defaults(task="Instinct-ACP-Finetune-G1-v0", num_envs=256)
    parser.add_argument(
        "--num_episodes",
        type=int,
        default=200,
        help="Minimum total goal episodes (converted to a fixed quota per env to avoid fast-failure survivor bias).",
    )
    parser.add_argument(
        "--episodes_per_env",
        type=int,
        default=None,
        help="Explicit fixed episode quota per env (overrides --num_episodes).",
    )
    parser.add_argument("--level", type=int, default=0, help="Fixed procedural terrain level (0..9) or -1 for uniform.")
    parser.add_argument("--goal_env_fraction", type=float, default=0.5, help="Fraction of envs assigned to goal reaching.")
    parser.add_argument("--max_steps", type=int, default=2000, help="Max rollout steps.")
    parser.add_argument("--debug_ref", action="store_true", help="Print ref-env 0..3 diagnostics for first 25 steps.")
    return parser


def _resolve_checkpoint(args, agent_cfg) -> str:
    from instinctlab.utils import instinct_rl_cli as cli

    if args.load_run is None:
        raise SystemExit("--load_run is required.")
    if args.checkpoint is not None:
        direct = os.path.join(os.path.expanduser(args.load_run), args.checkpoint)
        if os.path.isfile(direct):
            return direct
    _, resume_path = cli.play_run_dir(args, agent_cfg)
    return resume_path


def main():
    from isaaclab.app import launch_simulation

    import instinctlab.tasks  # noqa: F401
    from instinctlab.tasks.shadowing.acp import rollout_utils
    from instinctlab.tasks.shadowing.acp.goal_reaching import is_goal_env
    from instinctlab.utils import instinct_rl_cli as cli

    parser = _build_parser()
    args_cli, overrides = cli.parse_cli(parser, require_run_name=False)

    env_cfg, agent_cfg = cli.resolve_play_cfg(args_cli.task, overrides)
    cli.apply_play_cli(args_cli, env_cfg, agent_cfg)
    env_cfg.goal_env_fraction = args_cli.goal_env_fraction
    disable_eval_randomization(env_cfg)
    if args_cli.level >= 0:
        env_cfg.commands.goal_reaching.max_init_level = args_cli.level

    ckpt_path = _resolve_checkpoint(args_cli, agent_cfg)
    print(f"[INFO] Evaluating checkpoint: {ckpt_path}")

    with launch_simulation(env_cfg, args_cli):
        import gymnasium as gym

        from instinct_rl.runners import OnPolicyRunner

        from instinctlab.utils.wrappers import InstinctRlVecEnvWrapper

        env = InstinctRlVecEnvWrapper(gym.make(args_cli.task, cfg=env_cfg))
        runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=None, device=agent_cfg.device)
        runner.load(ckpt_path)
        if not rollout_utils.has_planner(runner):
            raise SystemExit(f"{type(runner.alg).__name__} has no contact planner.")
        runner.eval_mode()

        unwrapped = env.unwrapped
        goal_cmd = unwrapped.command_manager.get_term("goal_reaching")
        goal_mask = is_goal_env(unwrapped)

        assign_eval_terrains(
            goal_cmd.terrain_type,
            goal_cmd.terrain_level,
            goal_mask,
            num_types=goal_cmd.num_procedural_types,
            num_levels=goal_cmd.num_levels,
            level=args_cli.level,
        )

        env.set_training_iteration(10**9)
        obs, extras = env.reset()

        quotas = compute_env_episode_quotas(goal_mask, args_cli.num_episodes, args_cli.episodes_per_env)
        completed_per_env = torch.zeros(unwrapped.num_envs, dtype=torch.long)

        ref_total = 0
        ref_success = 0
        goal_stats: dict[str, dict[str, float]] = defaultdict(
            lambda: {"n": 0, "succ": 0, "min_d": 0.0, "oob": 0, "inv": 0, "ubc": 0, "to": 0}
        )

        for step in range(args_cli.max_steps):
            with torch.inference_mode():
                obs, _, dones, extras = rollout_utils.planner_step(runner, env, obs, extras)

            done_ids = dones.bool().nonzero().squeeze(-1)
            if args_cli.debug_ref and step < 25:
                rob = unwrapped.scene["robot"]
                mr = unwrapped.scene["motion_reference"]
                tm = unwrapped.termination_manager
                rpos = rob.data.root_pos_w.torch[:4]
                refpos = mr.data.base_pos_w[mr.ALL_INDICES[:4], mr.aiming_frame_idx[:4]]
                dz = (rpos[:, 2] - refpos[:, 2]).abs()
                dxy = (rpos[:, :2] - refpos[:, :2]).norm(dim=-1)
                bptf = tm.get_term("base_pos_too_far")[:4]
                bpg = tm.get_term("base_pg_too_far")[:4]
                print(
                    f"[DEBUG step={step:2d}] rpos0={rpos[0].round(decimals=2).tolist()} "
                    f"ref0={refpos[0].round(decimals=2).tolist()} dz={dz.round(decimals=3).tolist()} "
                    f"dxy={dxy.round(decimals=2).tolist()} bptf={bptf.tolist()} bpg={bpg.tolist()} "
                    f"done0..3={dones[:4].tolist()}"
                )
            if done_ids.numel() > 0:
                tm = unwrapped.termination_manager
                terminated = tm.terminated[done_ids]
                active_terms = set(tm.active_terms)
                for i_idx, env_id in enumerate(done_ids.tolist()):
                    if int(completed_per_env[env_id]) >= int(quotas[env_id]):
                        continue
                    completed_per_env[env_id] += 1
                    if goal_mask[env_id]:
                        tname = goal_cmd.procedural_type_names[int(goal_cmd.terrain_type[env_id])]
                        st = goal_stats[tname]
                        st["n"] += 1
                        # B9: post-step finished_* buffers include the final step before auto-reset
                        succ = bool(goal_cmd.finished_reached[env_id]) and (not bool(terminated[i_idx]))
                        st["succ"] += int(succ)
                        md = float(goal_cmd.finished_min_qualifying_dist[env_id])
                        st["min_d"] += md if md < 100.0 else 5.0
                        if "goal_out_of_bounds" in active_terms and bool(tm.get_term("goal_out_of_bounds")[env_id]):
                            st["oob"] += 1
                        elif "goal_inverted" in active_terms and bool(tm.get_term("goal_inverted")[env_id]):
                            st["inv"] += 1
                        elif "goal_upper_body_contact" in active_terms and bool(
                            tm.get_term("goal_upper_body_contact")[env_id]
                        ):
                            st["ubc"] += 1
                        elif "goal_time_out" in active_terms and bool(tm.get_term("goal_time_out")[env_id]):
                            st["to"] += 1
                    else:
                        ref_total += 1
                        if float(unwrapped.finished_reference_phase[env_id]) >= 0.9 and not bool(terminated[i_idx]):
                            ref_success += 1
            if bool((completed_per_env >= quotas).all()):
                break

        print("\n=== ACP Stage-3 Evaluation Summary ===")
        if ref_total > 0:
            ref_rate = 100.0 * ref_success / ref_total
            print(f"Reference envs (phase 0.0 -> >=0.9): {ref_success}/{ref_total} ({ref_rate:.1f}%)")
        total_g_succ = sum(s["succ"] for s in goal_stats.values())
        total_g_n = sum(s["n"] for s in goal_stats.values())
        print(
            f"Goal envs overall (level={args_cli.level}): {total_g_succ}/{total_g_n} "
            f"({100.0 * total_g_succ / max(total_g_n, 1):.1f}%)"
        )
        print(f"{'Terrain Type':<22} {'Succ':>10} {'Rate':>7} {'MinDist':>8} {'Inv':>5} {'UBC':>5} {'OOB':>5} {'TO':>5}")
        for tname in sorted(goal_stats):
            s = goal_stats[tname]
            n = max(s["n"], 1)
            print(
                f"{tname:<22} {int(s['succ']):>4}/{int(s['n']):<5} {100.0 * s['succ'] / n:>6.1f}% "
                f"{s['min_d'] / n:>8.2f} {int(s['inv']):>5} {int(s['ubc']):>5} {int(s['oob']):>5} {int(s['to']):>5}"
            )
        env.close()


if __name__ == "__main__":
    main()
