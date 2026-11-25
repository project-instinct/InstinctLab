"""An Instinct-RL environment that labels its own rollouts for a contact planner (ACP stages 2 and 3).

Runs a :class:`~instinctlab.tasks.shadowing.acp.hindsight_labeler.HindsightContactLabeler` configured by
``cfg.contact_labeler`` and puts the samples of the episodes that finished in a step into
``extras[cfg.contact_labeler.infos_key]`` (possibly empty), which reaches the algorithm as ``infos``.

Recording and admission:

- reference envs: recorded when the episode starts at a reference phase of at most ``start_phase_max``, admitted when
  it reaches ``end_phase_min``; partition = reference clip, group = the clip's terrain category;
- goal envs (stage 3, ``goal_reaching`` command): always recorded, admitted when the goal was reached (within the
  command's success radius and height tolerance; with ``goal_admission_requires_no_termination`` also without a
  failure termination), cut at the first step within the command's ``cut_radius``; partition = procedural tile,
  group = terrain type.
"""

from __future__ import annotations

import numpy as np
import os
import torch

import isaaclab.utils.math as math_utils
from isaaclab.envs.common import VecEnvStepReturn

from instinctlab.envs.manager_based_rl_env import InstinctRlEnv

from .contact_schedule import heading
from .goal_reaching import GoalReachingCommand, is_goal_env
from .hindsight_labeler import HindsightContactLabeler, HindsightContactLabelerCfg

GOAL_COMMAND_NAME = "goal_reaching"


class HindsightLabelingEnv(InstinctRlEnv):
    """:class:`InstinctRlEnv` with hindsight contact labeling (``cfg.contact_labeler``).

    The reference phase of an episode is (motion start time + elapsed time) / clip length of the scene's single motion
    buffer. ``finished_reference_phase`` keeps the phase each env's previous episode ended at.
    """

    def load_managers(self):
        super().load_managers()
        cfg: HindsightContactLabelerCfg = self.cfg.contact_labeler
        self._labeler_robot = self.scene[cfg.asset_name]
        self._labeler_sensor = self.scene.sensors[cfg.sensor_name]
        self._labeler_robot_body_ids = self._labeler_robot.find_bodies(cfg.body_names, preserve_order=True)[0]
        self._labeler_sensor_body_ids = self._labeler_sensor.find_bodies(cfg.body_names, preserve_order=True)[0]
        if not self._labeler_sensor.cfg.filter_prim_paths_expr:
            raise ValueError(
                f"the hindsight labeler needs {cfg.sensor_name!r} filtered to the terrain (filter_prim_paths_expr), so"
                " that its contacts exclude self-contacts"
            )
        if cfg.contact_point and not self._labeler_sensor.cfg.track_contact_points:
            raise ValueError(f"contact_point labels need {cfg.sensor_name!r} tracking contact points")
        motion_reference = self.scene[cfg.motion_reference_name]
        if len(motion_reference.motion_buffers) != 1:
            raise ValueError("the hindsight labeler's reference phase needs exactly one motion buffer")
        self._labeler_motion_buffer = next(iter(motion_reference.motion_buffers.values()))
        self._goal_command: GoalReachingCommand | None = (
            self.command_manager.get_term(GOAL_COMMAND_NAME)
            if GOAL_COMMAND_NAME in self.command_manager.active_terms
            else None
        )
        if cfg.partition_samples:
            # reference partition = clip, group = its terrain category (the clip's folder below the dataset group)
            buffer = self._labeler_motion_buffer
            root = os.path.expanduser(buffer.cfg.path)
            names = [os.path.relpath(f, root).split(os.sep) for f in buffer._all_motion_files]
            categories = [n[1] if len(n) > 2 else n[0] for n in names]
            category_ids = {c: i for i, c in enumerate(sorted(set(categories)))}
            self._labeler_clip_group = torch.tensor([category_ids[c] for c in categories], device=self.device)
            print(f"[INFO] Hindsight labels partitioned by clip ({len(categories)}), groups {category_ids}")
        term_dims = self.observation_manager.group_obs_term_dim[cfg.obs_group]
        obs_size = int(sum(np.prod(dims) for dims in term_dims))
        self.contact_labeler = HindsightContactLabeler(cfg, self.num_envs, obs_size, self.step_dt, self.device)
        self.finished_reference_phase = torch.zeros(self.num_envs, device=self.device)
        print(f"[INFO] Hindsight contact labeler: {cfg.num_slots} slots x {cfg.max_recorded_steps} steps")

    def reference_phase(self, env_ids: torch.Tensor) -> torch.Tensor:
        """Fraction of the reference clip reached by each env's episode so far."""
        buffer = self._labeler_motion_buffer
        assigned = buffer.env_ids_to_assigned_ids(env_ids).to(buffer.buffer_device)
        motion_ids = buffer._assigned_env_motion_selection[assigned]
        sequences = buffer._all_motion_sequences
        clip_length_s = sequences.buffer_length[motion_ids] / sequences.framerate[motion_ids]
        elapsed_s = self.episode_length_buf[env_ids].to(assigned.device) * self.step_dt
        return ((buffer._motion_buffer_start_time_s[assigned] + elapsed_s) / clip_length_s).to(self.device)

    def _record_labeler_step(self):
        cfg: HindsightContactLabelerCfg = self.cfg.contact_labeler
        group = self.obs_buf[cfg.obs_group]
        planner_obs = (
            torch.cat([v.flatten(start_dim=1) for v in group.values()], dim=1) if isinstance(group, dict) else group
        )
        robot = self._labeler_robot
        # terrain contact force: force_matrix_w is filtered to the terrain collider, excluding self-contacts
        sensor_data = self._labeler_sensor.data
        force = sensor_data.force_matrix_w.torch[:, self._labeler_sensor_body_ids].sum(dim=-2)
        magnitude = force[..., 2].abs() if cfg.use_vertical_force else force.norm(dim=-1)
        contact = magnitude > cfg.force_threshold
        body_pos_w = robot.data.body_link_pos_w.torch[:, self._labeler_robot_body_ids]
        if cfg.contact_point:
            # the averaged contact point with the terrain (the sensor's only filter); NaN without contact
            point = sensor_data.contact_pos_w.torch[:, self._labeler_sensor_body_ids, 0]
            use_point = contact & torch.isfinite(point).all(dim=-1)
            body_pos_w = torch.where(use_point.unsqueeze(-1), point, body_pos_w)
        positive_work = None
        if self.contact_labeler.emit_quality:
            power = robot.data.applied_torque.torch * robot.data.joint_vel.torch
            positive_work = power.clamp_min(0.0).sum(dim=-1) * self.step_dt
        self.contact_labeler.record(
            planner_obs,
            contact,
            body_pos_w,
            robot.data.root_pos_w.torch,
            heading(math_utils.yaw_quat(robot.data.root_quat_w.torch)),
            positive_work=positive_work,
        )

    def _finish_labeled_episodes(self, ids: torch.Tensor) -> None:
        """Hand the ending episodes of ``ids`` (data still intact) to the labeler with their admission and ids."""
        cfg: HindsightContactLabelerCfg = self.cfg.contact_labeler
        ref_phase = self.reference_phase(ids)
        self.finished_reference_phase[ids] = ref_phase
        admitted = ref_phase >= cfg.end_phase_min
        partition = group = cut_length = quality_denom = None
        if cfg.partition_samples:
            buffer = self._labeler_motion_buffer
            assigned = buffer.env_ids_to_assigned_ids(ids).to(buffer.buffer_device)
            partition = buffer._assigned_env_motion_selection[assigned].to(self.device).long()
            group = self._labeler_clip_group[partition]
        goal_mask = is_goal_env(self)[ids]
        if self._goal_command is not None and bool(goal_mask.any()):
            goal = self._goal_command
            goal_admitted = goal.reached[ids]
            if cfg.goal_admission_requires_no_termination:
                goal_admitted = goal_admitted & ~self.termination_manager.terminated[ids]
            admitted = torch.where(goal_mask, goal_admitted, admitted)
            if cfg.partition_samples:
                partition = torch.where(goal_mask, goal.replay_partition[ids], partition)
                group = torch.where(goal_mask, goal.replay_group[ids], group)
            cut_length = torch.where(goal_mask, goal.cut_step[ids], torch.full_like(ids, -1))
            quality_denom = torch.where(goal_mask, goal.initial_dist_xy[ids], torch.ones_like(goal.initial_dist_xy[ids]))
        self.contact_labeler.finish_episodes(
            ids,
            self.episode_length_buf[ids],
            admitted,
            partition=partition,
            group=group,
            cut_length=cut_length,
            quality_denom=quality_denom,
            buffer_id=goal_mask.long() if cfg.dual_buffer else None,
        )

    def _reset_idx(self, env_ids: torch.Tensor | slice):
        ids = torch.arange(self.num_envs, device=self.device)[env_ids]
        if self._goal_command is not None:
            # the command updates after the resets: count the last step of the ending goal episodes first, for the
            # labeler, the terrain curriculum and evaluations (finished_reached)
            self._goal_command.update_progress(ids)
        self._finish_labeled_episodes(ids)
        return_ = super()._reset_idx(env_ids)
        start_eligible = is_goal_env(self)[ids] | (self.reference_phase(ids) <= self.cfg.contact_labeler.start_phase_max)
        self.contact_labeler.start_episodes(ids, start_eligible)
        return return_

    def reset(self, *args, **kwargs):
        return_ = super().reset(*args, **kwargs)
        self._record_labeler_step()
        return return_

    def step(self, action: torch.Tensor) -> VecEnvStepReturn:
        return_ = super().step(action)
        self._record_labeler_step()
        samples = self.contact_labeler.pop_samples()
        self.extras[self.cfg.contact_labeler.infos_key] = samples
        stats = self.contact_labeler.stats
        self.extras["step"].update(
            {
                "hindsight_samples": float(samples["planner_obs"].shape[0]),
                "hindsight_recording_slots": float(self.contact_labeler.num_recording),
                **{f"hindsight_{k}": float(v) for k, v in stats.items()},
            }
        )
        for k in stats:
            stats[k] = 0
        return return_
