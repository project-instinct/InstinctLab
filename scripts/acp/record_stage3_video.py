"""Record a multi-terrain showcase MP4 of an ACP stage-3 checkpoint using IsaacLab's Kit visualizer + cv2.

Records consecutive clips across selected procedural terrains with a follow-cam, a green goal sphere marker,
planned contact sphere markers (cyan = feet, red = hands, yellow = knees/elbows/pelvis), and a status HUD overlay.

Usage (inside the container)::

    isaaclab -p scripts/acp/record_stage3_video.py \
        --task Instinct-ACP-Finetune-G1-Play-v0 \
        --load_run <run_dir> --checkpoint model_10000.pt \
        --viz kit --level 5 --steps_per_terrain 250 \
        --out stage3_l5.mp4
"""

from __future__ import annotations

import os
import torch

from isaaclab.app import launch_simulation

import instinctlab.tasks  # noqa: F401
from instinctlab.tasks.shadowing.acp import rollout_utils
from instinctlab.utils import instinct_rl_cli as cli

parser = cli.build_play_parser()
parser.set_defaults(task="Instinct-ACP-Finetune-G1-Play-v0")
parser.add_argument("--level", type=int, default=8)
parser.add_argument("--steps_per_terrain", type=int, default=250)
parser.add_argument("--width", type=int, default=1280)
parser.add_argument("--height", type=int, default=720)
parser.add_argument(
    "--terrains",
    nargs="+",
    default=[
        "dataset_steps",
        "dataset_climbs",
        "stairs_up",
        "stairs_down",
        "walled_stairs",
        "box_ascent",
        "box_descent",
        "box_up_down",
        "gaps",
        "double_stones",
        "beam_pallets",
        "slope_rough",
    ],
)
parser.add_argument("--out", type=str, required=True)
args_cli, overrides = cli.parse_cli(parser, require_run_name=False)

HAND_INDICES = (4, 5)  # left_wrist_yaw_link, right_wrist_yaw_link in CONTACT_BODIES


def _resolve_checkpoint(args, agent_cfg) -> str:
    if args.load_run is None:
        raise SystemExit("--load_run is required.")
    if args.checkpoint is not None:
        direct = os.path.join(os.path.expanduser(args.load_run), args.checkpoint)
        if os.path.isfile(direct):
            return direct
    _, resume_path = cli.play_run_dir(args, agent_cfg)
    return resume_path


def main():
    num_envs = 12
    env_cfg, agent_cfg = cli.resolve_play_cfg(args_cli.task, overrides)
    cli.update_instinct_rl_cfg(agent_cfg, args_cli)
    env_cfg.scene.num_envs = num_envs
    env_cfg.goal_env_fraction = 1.0
    env_cfg.curriculum = None
    env_cfg.commands.goal_reaching.max_init_level = args_cli.level
    for visualizer_cfg in env_cfg.sim.visualizer_cfgs:
        visualizer_cfg.backend.origin_type = "world"
        visualizer_cfg.headless = True
        visualizer_cfg.window.size = (args_cli.width, args_cli.height)

    ckpt_path = _resolve_checkpoint(args_cli, agent_cfg)
    print(f"[INFO] Recording {args_cli.width}x{args_cli.height} video for {ckpt_path} -> {args_cli.out}")

    with launch_simulation(env_cfg, args_cli):
        import cv2
        import gymnasium as gym
        import numpy as np

        from instinct_rl.runners import OnPolicyRunner

        import isaaclab.sim as sim_utils
        import isaaclab.utils.math as math_utils
        from isaaclab.markers import VisualizationMarkers, VisualizationMarkersCfg

        from instinctlab.utils.wrappers import InstinctRlVecEnvWrapper

        env = InstinctRlVecEnvWrapper(gym.make(args_cli.task, cfg=env_cfg))
        runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=None, device=agent_cfg.device)
        runner.load(ckpt_path)
        if not rollout_utils.has_planner(runner):
            raise SystemExit(f"{type(runner.alg).__name__} has no contact planner.")
        runner.eval_mode()

        alg = runner.alg
        unwrapped = env.unwrapped
        device = unwrapped.device
        goal_cmd = unwrapped.command_manager.get_term("goal_reaching")
        contact_term = unwrapped.command_manager.get_term("contact_schedule")
        robot = unwrapped.scene["robot"]
        sensor = unwrapped.scene.sensors["contact_forces"]
        sensor_body_ids, _ = sensor.find_bodies(contact_term.body_names, preserve_order=True)
        hand_sensor_ids = [sensor_body_ids[i] for i in HAND_INDICES]

        viz = next((v for v in unwrapped.sim.visualizers if hasattr(v, "render_rgb_array")), None)
        if viz is None:
            raise RuntimeError("No rgb-capable visualizer found; pass --viz kit.")

        goal_marker = VisualizationMarkers(
            VisualizationMarkersCfg(
                prim_path="/Visuals/Stage3Goal",
                markers={
                    "goal": sim_utils.SphereCfg(
                        radius=0.16,
                        visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.1, 0.95, 0.3)),
                    )
                },
            )
        )
        contact_markers = VisualizationMarkers(
            VisualizationMarkersCfg(
                prim_path="/Visuals/PlannedContacts",
                markers={
                    "foot": sim_utils.SphereCfg(
                        radius=0.065,
                        visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.1, 0.85, 1.0)),
                    ),
                    "hand": sim_utils.SphereCfg(
                        radius=0.075,
                        visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(1.0, 0.2, 0.1)),
                    ),
                    "other": sim_utils.SphereCfg(
                        radius=0.060,
                        visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(1.0, 0.9, 0.1)),
                    ),
                },
            )
        )
        body_marker_proto = torch.tensor([0, 0, 2, 2, 1, 1, 2, 2, 2], dtype=torch.long, device=device)
        hidden_pos = torch.tensor([[0.0, 0.0, -100.0]], device=device)

        name_to_env = {name: i for i, name in enumerate(goal_cmd.procedural_type_names) if i < num_envs}
        selected = [(t, name_to_env[t]) for t in args_cli.terrains if t in name_to_env]
        print(f"[INFO] Recording terrains (level {args_cli.level}): {selected}")

        env.set_training_iteration(10**9)
        os.makedirs(os.path.dirname(os.path.abspath(args_cli.out)), exist_ok=True)
        writer = None
        fps = int(round(1.0 / unwrapped.step_dt))
        total_frames = 0

        for tname, env_idx in selected:
            goal_cmd.terrain_level.fill_(args_cli.level)
            obs, extras = env.reset()
            plan_hand_cnt = 0
            sim_hand_cnt = 0
            n_steps_done = 0
            ended_done = False
            for _ in range(args_cli.steps_per_terrain):
                rpos_t = robot.data.root_pos_w.torch[env_idx : env_idx + 1]
                rquat_t = robot.data.root_quat_w.torch[env_idx : env_idx + 1]
                rpos = rpos_t[0].cpu().numpy()
                gpos = goal_cmd.goal_pos_w[env_idx : env_idx + 1]
                goal_marker.visualize(translations=gpos)
                gb = goal_cmd.goal_b[env_idx].cpu().numpy()

                eye = (float(rpos[0] - 2.6), float(rpos[1] - 2.2), float(rpos[2] + 1.4))
                target = (float(rpos[0] + 0.3), float(rpos[1]), float(rpos[2] - 0.1))
                unwrapped.sim.set_camera_view(eye=eye, target=target)

                with torch.inference_mode():
                    actions = rollout_utils.planner_actions(runner, env, obs, extras)
                    feedback = alg.get_policy_feedback()

                    occ = feedback[alg.planner_occupancy_feedback_key][env_idx]
                    planned_b = feedback[alg.planner_positions_feedback_key][env_idx].reshape(-1, 3)
                    yaw_q = math_utils.yaw_quat(rquat_t).expand(planned_b.shape[0], -1)
                    planned_w = math_utils.quat_apply(yaw_q, planned_b) + rpos_t
                    active_mask = occ > 0.5
                    marker_pos = torch.where(active_mask.unsqueeze(-1), planned_w, hidden_pos.expand_as(planned_w))
                    contact_markers.visualize(translations=marker_pos, marker_indices=body_marker_proto)

                    pf_l, pf_r = int(occ[0].item() > 0.5), int(occ[1].item() > 0.5)
                    pl_l, pl_r = int(occ[HAND_INDICES[0]].item() > 0.5), int(occ[HAND_INDICES[1]].item() > 0.5)
                    p_other = int(active_mask[[2, 3, 6, 7, 8]].sum().item())

                    obs, _, dones, extras = env.step(actions)
                    net_f = sensor.data.net_forces_w.torch[env_idx, hand_sensor_ids, :].norm(dim=-1)
                    f_l = float(net_f[0].item())
                    f_r = float(net_f[1].item())

                n_steps_done += 1
                if pl_l or pl_r:
                    plan_hand_cnt += 1
                if (f_l > 5.0) or (f_r > 5.0):
                    sim_hand_cnt += 1

                done_now = bool(dones[env_idx])
                d_g = (
                    float(goal_cmd.finished_min_qualifying_dist[env_idx])
                    if done_now
                    else float(goal_cmd.dist_xy[env_idx])
                )
                reached = bool(goal_cmd.finished_reached[env_idx]) if done_now else bool(goal_cmd.reached[env_idx])

                frame = viz.render_rgb_array()
                if frame is not None:
                    bgr = cv2.cvtColor(np.asarray(frame, dtype=np.uint8), cv2.COLOR_RGB2BGR)
                    if writer is None:
                        h, w = bgr.shape[:2]
                        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                        writer = cv2.VideoWriter(args_cli.out, fourcc, fps, (w, h))
                    dyaw_deg = float(np.degrees(gb[2]))
                    hand_active = (f_l > 5.0) or (f_r > 5.0)
                    line1 = (
                        f"ACP Stage-3 | {tname} (L{args_cli.level}) | "
                        f"d_xy={d_g:.2f}m | reached={'YES' if reached else 'no'}"
                    )
                    line2 = f"Goal(green): dir=({gb[0]:+.2f},{gb[1]:+.2f}) dyaw={dyaw_deg:+.0f}deg"
                    line3 = (
                        f"Plan: Feet(cyan)={pf_l}/{pf_r} Hands(red)={pl_l}/{pl_r} Oth(yel)={p_other} | "
                        f"SimHand F: L={f_l:4.0f}N R={f_r:4.0f}N"
                    )
                    cv2.rectangle(bgr, (10, 10), (960, 106), (20, 20, 24), -1)
                    cv2.putText(
                        bgr,
                        line1,
                        (20, 34),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.64,
                        (0, 255, 120) if reached else (240, 240, 240),
                        2,
                        cv2.LINE_AA,
                    )
                    cv2.putText(
                        bgr, line2, (20, 64), cv2.FONT_HERSHEY_SIMPLEX, 0.60, (100, 255, 140), 2, cv2.LINE_AA
                    )
                    cv2.putText(
                        bgr,
                        line3,
                        (20, 94),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.58,
                        (80, 160, 255) if (pl_l or pl_r or hand_active) else (200, 200, 210),
                        2,
                        cv2.LINE_AA,
                    )
                    writer.write(bgr)
                    total_frames += 1

                if done_now:
                    ended_done = True
                    break

            final_reached = bool(goal_cmd.finished_reached[env_idx]) if ended_done else bool(goal_cmd.reached[env_idx])
            final_d = (
                float(goal_cmd.finished_min_qualifying_dist[env_idx])
                if ended_done
                else float(goal_cmd.dist_xy[env_idx])
            )
            print(
                f"  [{tname:15s}] steps={n_steps_done:3d} reached={final_reached} "
                f"d_xy={final_d:.2f}m plan_hand={plan_hand_cnt} sim_hand={sim_hand_cnt}"
            )

        if writer is not None:
            writer.release()
            print(f"[INFO] Saved video ({total_frames} frames): {args_cli.out}")
        else:
            print("[WARN] No frames captured!")
        env.close()


if __name__ == "__main__":
    main()
