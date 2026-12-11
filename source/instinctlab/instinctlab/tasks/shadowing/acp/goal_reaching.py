"""Goal-reaching MDP components for ACP stage-3 fine-tuning on procedural terrains.

The stage-3 env mixes reference-following envs (the first ones) with goal-reaching envs (the last
``round(cfg.goal_env_fraction * num_envs)``, read at runtime so a ``scene.num_envs`` or fraction override holds).

- Env-type helpers: :func:`is_goal_env`, :func:`env_type_obs`, :func:`for_env_type`.
- :class:`GoalReachingCommand`: per-env procedural tile, goal sampled on the tile's ``"target"`` flat patches, goal
  encoding with ``r = 0.5`` m, episode progress (closest qualifying distance, reach, cut step) and the per-terrain
  style masks of the rewards.
- Observations: :func:`combined_goal`, :func:`goal_dist_xy`, :func:`goal_delta_z`, :func:`goal_normalized_time`,
  :func:`planned_contacts_obs`.
- Events and terminations: :func:`reset_goal_envs`, :func:`goal_time_out`, :func:`goal_out_of_bounds`,
  :func:`goal_inverted`, :func:`goal_upper_body_contact`, :func:`goal_no_progress`.
- Rewards (paper Table 3 goal terms): :func:`move2goal`, :func:`standatgoal`, :func:`goal_flat_orientation`,
  :func:`goal_stumbling`, :func:`goal_slippage`, :func:`goal_ang_vel_xy`.
- Curriculum: :class:`GoalTerrainLevels`.
"""

from __future__ import annotations

import torch
from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING

import isaaclab.utils.math as math_utils
from isaaclab.managers import CommandTerm, CommandTermCfg, CurriculumTermCfg, ManagerTermBase, SceneEntityCfg
from isaaclab.utils.configclass import configclass

from instinctlab.terrains.trimesh.mesh_terrains_cfg import MotionMatchedTerrainCfg

from .contact_schedule import heading

if TYPE_CHECKING:
    from isaaclab.assets import Articulation
    from isaaclab.envs import ManagerBasedRLEnv
    from isaaclab.sensors import ContactSensor


# -- env-type helpers ---------------------------------------------------------------------------


def num_goal_envs(env: ManagerBasedRLEnv) -> int:
    """``round(env.cfg.goal_env_fraction * num_envs)``; 0 for tasks without ``goal_env_fraction``."""
    return int(round(getattr(env.cfg, "goal_env_fraction", 0.0) * env.num_envs))


def is_goal_env(env: ManagerBasedRLEnv) -> torch.Tensor:
    """``(N,)`` bool mask: True for goal-reaching envs (the last :func:`num_goal_envs` envs)."""
    return torch.arange(env.num_envs, device=env.device) >= env.num_envs - num_goal_envs(env)


def env_type_obs(env: ManagerBasedRLEnv) -> torch.Tensor:
    """``(N, 2)`` one-hot observation: ``[1, 0]`` for reference envs, ``[0, 1]`` for goal envs."""
    goal = is_goal_env(env).float()
    return torch.stack([1.0 - goal, goal], dim=-1)


def for_env_type(
    env: ManagerBasedRLEnv,
    func: Callable[..., torch.Tensor],
    goal: bool = False,
    func_params: dict | None = None,
) -> torch.Tensor:
    """Apply a boolean termination term ``func`` to only reference envs (``goal=False``) or goal envs."""
    params = func_params or {}
    for v in params.values():
        if isinstance(v, SceneEntityCfg) and not getattr(v, "_resolved", False):
            v.resolve(env.scene)
            v._resolved = True
    mask = is_goal_env(env) if goal else ~is_goal_env(env)
    return func(env, **params).bool() & mask


# -- per-terrain style masks (paper Table 3: T_ori, T_st, T_sl, T_omega) -------------------------

TERRAIN_MASK_KEYS = ("T_ori", "T_st", "T_sl", "T_omega")
_FOOT = {"T_ori": 1.0, "T_st": 1.0, "T_sl": 1.0, "T_omega": 1.0}
_WHOLE_BODY = {"T_ori": 0.0, "T_st": 0.0, "T_sl": 0.0, "T_omega": 0.0}
DEFAULT_TERRAIN_MASKS: dict[str, dict[str, float]] = {
    # foot-dominant terrains: upright style terms on; stairs cap move2goal's speed at 0.8 m/s
    "dataset_steps": dict(_FOOT),
    "stairs_up": {**_FOOT, "v_max": 0.8},
    "stairs_down": {**_FOOT, "v_max": 0.8},
    "walled_stairs": {**_FOOT, "v_max": 0.8},
    "slope_rough": dict(_FOOT),
    "gaps": dict(_FOOT),
    "double_stones": dict(_FOOT),
    "beam_pallets": dict(_FOOT),
    # whole-body climbing terrains (hands, knees and pelvis on the obstacle): style terms off
    "dataset_climbs": dict(_WHOLE_BODY),
    "box_ascent": dict(_WHOLE_BODY),
    "box_descent": dict(_WHOLE_BODY),
    "box_up_down": dict(_WHOLE_BODY),
}
"""Per procedural terrain name: the style masks ``TERRAIN_MASK_KEYS`` and, optionally, ``v_max`` (else the reward's
``v_max`` parameter)."""


# -- goal command -------------------------------------------------------------------------------


def encode_goal_b(
    root_pos_w: torch.Tensor,
    root_quat_w: torch.Tensor,
    goal_pos_w: torch.Tensor,
    goal_heading: torch.Tensor,
    goal_radius: float = 0.5,
) -> torch.Tensor:
    """``(N, 3)``: ``d_xy / max(|d_xy|, goal_radius)`` in body-yaw frame + relative heading in [-pi, pi)."""
    offset = math_utils.quat_apply_inverse(math_utils.yaw_quat(root_quat_w), goal_pos_w - root_pos_w)[:, :2]
    direction = offset / offset.norm(dim=-1, keepdim=True).clamp_min(goal_radius)
    rel_heading = math_utils.wrap_to_pi(goal_heading - heading(root_quat_w))
    return torch.cat([direction, rel_heading.unsqueeze(-1)], dim=-1)


def terrain_mask_table(
    names: Sequence[str], masks: dict[str, dict[str, float]], device
) -> tuple[dict[str, torch.Tensor], torch.Tensor]:
    """``({key: (K,)}, v_max (K,))`` of the procedural terrains ``names``; ``v_max`` is NaN where ``masks`` gives
    none. Raises KeyError naming the terrains (or keys) ``masks`` does not cover."""
    missing = [n for n in names if n not in masks]
    if missing:
        raise KeyError(f"terrain_masks has no entry for the procedural terrains {missing}")
    table = {}
    for key in TERRAIN_MASK_KEYS:
        lacking = [n for n in names if key not in masks[n]]
        if lacking:
            raise KeyError(f"terrain_masks has no {key!r} for the procedural terrains {lacking}")
        table[key] = torch.tensor([float(masks[n][key]) for n in names], device=device)
    v_max = torch.tensor([float(masks[n].get("v_max", float("nan"))) for n in names], device=device)
    return table, v_max


class GoalReachingCommand(CommandTerm):
    """Per-env procedural terrain tile, goal, and episode progress of the goal envs.

    The procedural tiles are the terrain columns whose sub-terrain is not motion-matched; their sub-terrain config
    names its type with ``terrain_name``. A tile is (row, procedural column); its partition id
    (:attr:`replay_partition`) is ``terrain_type * num_rows + row``.
    """

    cfg: GoalReachingCommandCfg

    def __init__(self, cfg: GoalReachingCommandCfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        self.robot: Articulation = env.scene[cfg.asset_name]
        self.terrain = env.scene.terrain
        self.num_levels = cfg.num_levels

        origins = self.terrain.terrain_origins  # (num_rows, num_cols, 3)
        self.num_rows, self.num_cols = int(origins.shape[0]), int(origins.shape[1])
        sub_cfgs = self.terrain.subterrain_specific_cfgs  # FiledTerrainGenerator, row-major
        proc_cols = [c for c in range(self.num_cols) if not isinstance(sub_cfgs[c], MotionMatchedTerrainCfg)]
        if not proc_cols:
            raise ValueError("GoalReachingCommand found no procedural (non-motion-matched) terrain columns.")
        self.procedural_type_names: list[str] = [sub_cfgs[c].terrain_name for c in proc_cols]
        self.procedural_col_ids = torch.tensor(proc_cols, dtype=torch.long, device=self.device)
        self.num_procedural_types = len(proc_cols)
        self.target_patches: torch.Tensor = self.terrain.flat_patches["target"]  # (rows, cols, P, 3)
        self.tile_size = tuple(self.terrain.cfg.terrain_generator.size)

        if cfg.use_terrain_masks:
            self._terrain_masks, self._terrain_v_max = terrain_mask_table(
                self.procedural_type_names, cfg.terrain_masks, self.device
            )

        n = self.num_envs
        self.terrain_type = torch.arange(n, dtype=torch.long, device=self.device) % self.num_procedural_types
        self.terrain_level = torch.randint(0, cfg.max_init_level + 1, (n,), dtype=torch.long, device=self.device)
        self.tile_row = torch.zeros(n, dtype=torch.long, device=self.device)
        self.tile_col = self.procedural_col_ids[self.terrain_type].clone()
        self.spawn_pos_w = torch.zeros(n, 3, device=self.device)
        self.goal_pos_w = torch.zeros(n, 3, device=self.device)
        self.goal_heading = torch.zeros(n, device=self.device)
        self.initial_dist_xy = torch.ones(n, device=self.device)
        self.min_qualifying_dist = torch.full((n,), float("inf"), device=self.device)
        self.reached = torch.zeros(n, dtype=torch.bool, device=self.device)
        self.cut_step = torch.full((n,), -1, dtype=torch.long, device=self.device)
        self.best_dist_xy = torch.full((n,), float("inf"), device=self.device)
        self.time_since_progress_s = torch.zeros(n, device=self.device)
        # outcome of each env's previous episode, kept when :meth:`sample_goals` starts the next one
        self.finished_reached = torch.zeros(n, dtype=torch.bool, device=self.device)
        self.finished_min_qualifying_dist = torch.full((n,), float("inf"), device=self.device)

    @property
    def command(self) -> torch.Tensor:
        return self.goal_b

    @property
    def goal_b(self) -> torch.Tensor:
        return encode_goal_b(
            self.robot.data.root_pos_w.torch,
            self.robot.data.root_quat_w.torch,
            self.goal_pos_w,
            self.goal_heading,
            self.cfg.goal_radius,
        )

    @property
    def dist_xy(self) -> torch.Tensor:
        return (self.goal_pos_w[:, :2] - self.robot.data.root_pos_w.torch[:, :2]).norm(dim=-1)

    @property
    def delta_z(self) -> torch.Tensor:
        return self.goal_pos_w[:, 2] - self.robot.data.root_pos_w.torch[:, 2]

    @property
    def replay_partition(self) -> torch.Tensor:
        """``(N,)`` tile id ``terrain_type * num_rows + tile_row`` in ``[0, num_procedural_types * num_rows)``."""
        return self.terrain_type * self.num_rows + self.tile_row

    @property
    def replay_group(self) -> torch.Tensor:
        return self.terrain_type

    def terrain_mask(self, key: str) -> torch.Tensor:
        """``(N,)`` style mask ``key`` (one of ``TERRAIN_MASK_KEYS``) of each env's terrain; 1 without masks."""
        if not self.cfg.use_terrain_masks:
            return torch.ones(self.num_envs, device=self.device)
        return self._terrain_masks[key][self.terrain_type]

    def speed_limit(self, v_max: float) -> torch.Tensor:
        """``(N,)`` move2goal speed limit: the terrain's ``v_max`` where the masks give one, else ``v_max``."""
        if not self.cfg.use_terrain_masks:
            return torch.full((self.num_envs,), v_max, device=self.device)
        per_type = self._terrain_v_max[self.terrain_type]
        return torch.where(torch.isnan(per_type), torch.full_like(per_type, v_max), per_type)

    def _level_to_row(self, levels: torch.Tensor) -> torch.Tensor:
        """Map logical levels ``0..num_levels-1`` to a random row in that level's difficulty band."""
        low = (levels * self.num_rows) // self.num_levels
        high = torch.maximum(((levels + 1) * self.num_rows) // self.num_levels, low + 1).clamp(max=self.num_rows)
        span = (high - low).clamp(min=1)
        offset = torch.minimum((torch.rand(levels.shape, device=self.device) * span.float()).long(), span - 1)
        return (low + offset).clamp(0, self.num_rows - 1)

    def sample_goals(self, env_ids: torch.Tensor) -> None:
        """Start a new episode for ``env_ids``: tile row of their level, spawn at the tile origin, goal on a target
        patch at ``goal_dist_range`` from the spawn (any patch if none is in range)."""
        if env_ids.numel() == 0:
            return
        self.finished_reached[env_ids] = self.reached[env_ids]
        self.finished_min_qualifying_dist[env_ids] = self.min_qualifying_dist[env_ids]
        rows = self._level_to_row(self.terrain_level[env_ids])
        cols = self.procedural_col_ids[self.terrain_type[env_ids]]
        self.tile_row[env_ids] = rows
        self.tile_col[env_ids] = cols
        spawn = self.terrain.terrain_origins[rows, cols]
        self.spawn_pos_w[env_ids] = spawn

        d_min, d_max = self.cfg.goal_dist_range
        patches = self.target_patches[rows, cols]  # (M, P, 3)
        dists = (patches[..., :2] - spawn[:, None, :2]).norm(dim=-1)
        in_range = ((dists >= d_min) & (dists <= d_max)).float()
        weights = torch.where(in_range.sum(dim=-1, keepdim=True) > 0, in_range, torch.ones_like(in_range))
        target = patches[torch.arange(len(env_ids), device=self.device), torch.multinomial(weights, 1).squeeze(-1)]
        # z_goal = patch height + standing base height
        target = target + torch.tensor([0.0, 0.0, self.cfg.default_base_height], device=self.device)
        self.goal_pos_w[env_ids] = target

        delta_xy = target[:, :2] - spawn[:, :2]
        self.goal_heading[env_ids] = torch.atan2(delta_xy[:, 1], delta_xy[:, 0])
        init_d = delta_xy.norm(dim=-1)
        self.initial_dist_xy[env_ids] = init_d
        self.min_qualifying_dist[env_ids] = float("inf")
        self.reached[env_ids] = False
        self.cut_step[env_ids] = -1
        self.best_dist_xy[env_ids] = init_d
        self.time_since_progress_s[env_ids] = 0.0

    def update_progress(self, env_ids: torch.Tensor | None = None) -> None:
        """Update the episode progress of the goal envs among ``env_ids`` (all envs if None) from the current state.

        The command manager calls it every step after the resets; ``HindsightLabelingEnv`` also calls it for the
        envs it is about to reset, so their last step counts before the episode is labeled and scored.
        """
        ids = slice(None) if env_ids is None else env_ids
        goal = is_goal_env(self._env)[ids]
        d_xy, dz = self.dist_xy[ids], self.delta_z[ids].abs()
        qualifying = goal & (dz < self.cfg.z_tolerance)
        self.min_qualifying_dist[ids] = torch.where(
            qualifying, torch.minimum(self.min_qualifying_dist[ids], d_xy), self.min_qualifying_dist[ids]
        )
        self.reached[ids] |= qualifying & (d_xy < self.cfg.success_radius)
        # first qualifying step within cut_radius: the hindsight labeler truncates the goal episode there
        hit_cut = qualifying & (self.cut_step[ids] < 0) & (d_xy < self.cfg.cut_radius)
        self.cut_step[ids] = torch.where(hit_cut, self._env.episode_length_buf[ids], self.cut_step[ids])
        improved = goal & (d_xy < self.best_dist_xy[ids] - self.cfg.progress_min_delta_m)
        self.best_dist_xy[ids] = torch.where(improved, d_xy, self.best_dist_xy[ids])
        self.time_since_progress_s[ids] = torch.where(
            improved, torch.zeros_like(d_xy), self.time_since_progress_s[ids] + self._env.step_dt
        )

    def _resample_command(self, env_ids: Sequence[int] | slice):
        # Goals are sampled in ``reset_goal_envs`` (a reset event) right before the robot is placed at the spawn;
        # ``command_manager.reset`` runs after the events and must not draw a new tile.
        pass

    def _update_metrics(self):
        pass

    def _update_command(self):
        self.update_progress()


@configclass
class GoalReachingCommandCfg(CommandTermCfg):
    class_type: type = GoalReachingCommand

    asset_name: str = "robot"
    resampling_time_range: tuple[float, float] = (1e9, 1e9)
    num_levels: int = 10
    max_init_level: int = 0
    default_base_height: float = 0.84
    """Standing torso_link height of the torso-rooted G1 (init_state.pos[2] = 0.82, mocap ~0.84 m)."""
    spawn_height_clearance: float = 0.04
    """Extra vertical clearance at reset so the feet spawn above the terrain surface."""
    goal_radius: float = 0.5
    """ACP's r = 0.5 m of the goal encoding."""
    goal_dist_range: tuple[float, float] = (2.0, 6.5)
    """Horizontal distance range from the spawn to the target patch."""
    success_radius: float = 0.5
    z_tolerance: float = 0.1
    """A goal is reached within ``success_radius`` horizontally and ``z_tolerance`` vertically (official ACP)."""
    cut_radius: float = 0.2
    """The hindsight labeler cuts admitted goal episodes at their first step within this horizontal distance."""
    goal_episode_length_s: float = 15.0
    progress_min_delta_m: float = 0.25
    """Distance improvement that resets ``time_since_progress_s`` (for :func:`goal_no_progress`)."""
    use_terrain_masks: bool = True
    """Scale the goal style rewards by the per-terrain masks of ``terrain_masks`` (paper Table 3); every procedural
    terrain must have an entry."""
    terrain_masks: dict[str, dict[str, float]] = DEFAULT_TERRAIN_MASKS


# -- observations -------------------------------------------------------------------------------


def combined_goal(env: ManagerBasedRLEnv, ref_command_name: str, goal_command_name: str) -> torch.Tensor:
    """``(N, 3)``: reference goal for reference envs, procedural terrain goal for goal envs."""
    ref_goal = env.command_manager.get_term(ref_command_name).goal_b
    goal_goal = env.command_manager.get_term(goal_command_name).goal_b
    return torch.where(is_goal_env(env).unsqueeze(-1), goal_goal, ref_goal)


def goal_dist_xy(env: ManagerBasedRLEnv, command_name: str) -> torch.Tensor:
    """``(N, 1)`` horizontal distance to the goal (0 for reference envs)."""
    cmd: GoalReachingCommand = env.command_manager.get_term(command_name)
    return (cmd.dist_xy * is_goal_env(env).float()).unsqueeze(-1)


def goal_delta_z(env: ManagerBasedRLEnv, command_name: str) -> torch.Tensor:
    """``(N, 1)`` ``z_goal - z_base`` (0 for reference envs)."""
    cmd: GoalReachingCommand = env.command_manager.get_term(command_name)
    return (cmd.delta_z * is_goal_env(env).float()).unsqueeze(-1)


def goal_normalized_time(env: ManagerBasedRLEnv, command_name: str) -> torch.Tensor:
    """``(N, 1)`` elapsed time divided by ``goal_episode_length_s``."""
    cmd: GoalReachingCommand = env.command_manager.get_term(command_name)
    t = (env.episode_length_buf.float() * env.step_dt) / cmd.cfg.goal_episode_length_s
    return t.clamp(0.0, 1.0).unsqueeze(-1)


def planned_contacts_obs(
    env: ManagerBasedRLEnv, num_bodies: int = 9, positions_key: str = "planned_contacts"
) -> torch.Tensor:
    """``(N, num_bodies * 3)`` planned contacts from ``env.policy_feedback`` (zeros before the first act).

    ``PlannerAlgoMixin`` overwrites this slot in ``critic_goal`` with fresh planner targets at every ``act()`` and
    ``compute_returns()`` (``planner_critic_targets``).
    """
    if positions_key in env.policy_feedback:
        return env.policy_feedback[positions_key].reshape(env.num_envs, num_bodies * 3)
    return torch.zeros(env.num_envs, num_bodies * 3, device=env.device)


# -- events & terminations ----------------------------------------------------------------------


def reset_goal_envs(
    env: ManagerBasedRLEnv,
    env_ids: torch.Tensor | slice,
    command_name: str = "goal_reaching",
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    pos_z_range: tuple[float, float] = (0.0, 0.05),
    yaw_range: tuple[float, float] = (-0.4, 0.4),
    joint_pos_range: tuple[float, float] = (-0.2, 0.2),
) -> None:
    """Reset goal envs standing at their tile's spawn, facing start->goal + U(yaw_range)."""
    ids = torch.arange(env.num_envs, device=env.device)[env_ids]
    goal_ids = ids[is_goal_env(env)[ids]]
    if goal_ids.numel() == 0:
        return
    cmd: GoalReachingCommand = env.command_manager.get_term(command_name)
    cmd.sample_goals(goal_ids)
    robot: Articulation = env.scene[asset_cfg.name]

    root_state = robot.data.default_root_state.torch[goal_ids].clone()
    root_state[:, :3] = cmd.spawn_pos_w[goal_ids]
    dz = pos_z_range[0] + torch.rand(len(goal_ids), device=env.device) * (pos_z_range[1] - pos_z_range[0])
    root_state[:, 2] += cmd.cfg.default_base_height + cmd.cfg.spawn_height_clearance + dz
    yaw = cmd.goal_heading[goal_ids] + (
        yaw_range[0] + torch.rand(len(goal_ids), device=env.device) * (yaw_range[1] - yaw_range[0])
    )
    zeros = torch.zeros_like(yaw)
    root_state[:, 3:7] = math_utils.quat_from_euler_xyz(zeros, zeros, yaw)
    root_state[:, 7:13] = 0.0
    robot.write_root_state_to_sim(root_state, env_ids=goal_ids)

    joint_pos = robot.data.default_joint_pos.torch[goal_ids].clone()
    joint_pos += joint_pos_range[0] + torch.rand_like(joint_pos) * (joint_pos_range[1] - joint_pos_range[0])
    soft_limits = robot.data.soft_joint_pos_limits.torch[goal_ids]
    joint_pos = torch.clamp(joint_pos, soft_limits[..., 0], soft_limits[..., 1])
    robot.write_joint_state_to_sim(joint_pos, torch.zeros_like(joint_pos), env_ids=goal_ids)


def goal_time_out(env: ManagerBasedRLEnv, max_episode_length_s: float = 15.0) -> torch.Tensor:
    """Goal-env timeout at ``max_episode_length_s``."""
    max_steps = int(round(max_episode_length_s / env.step_dt))
    return (env.episode_length_buf >= max_steps) & is_goal_env(env)


def goal_out_of_bounds(
    env: ManagerBasedRLEnv,
    command_name: str = "goal_reaching",
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    margin: float = 0.25,
    min_z_offset: float = -3.0,
) -> torch.Tensor:
    """Goal-env failure: the base leaves the tile around the spawn-goal midpoint or falls below the tile floor."""
    cmd: GoalReachingCommand = env.command_manager.get_term(command_name)
    pos_w = env.scene[asset_cfg.name].data.root_pos_w.torch
    # centered on the midpoint of (spawn, goal): the directional tiles' spawns sit off the tile center in -x
    center_xy = 0.5 * (cmd.spawn_pos_w[:, :2] + cmd.goal_pos_w[:, :2])
    rel = (pos_w[:, :2] - center_xy).abs()
    half_x = 0.5 * cmd.tile_size[0] - margin
    half_y = 0.5 * cmd.tile_size[1] - margin
    min_floor_z = torch.minimum(cmd.spawn_pos_w[:, 2], cmd.goal_pos_w[:, 2] - cmd.cfg.default_base_height)
    out = (rel[:, 0] > half_x) | (rel[:, 1] > half_y) | (pos_w[:, 2] < min_floor_z + min_z_offset)
    return out & is_goal_env(env)


def goal_inverted(
    env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"), limit: float = 0.2
) -> torch.Tensor:
    """Goal-env failure: the base is near inverted, ``g_z > limit`` of the gravity in the base frame (upright -1).

    Climbing tilts the torso far; only a base turned past horizontal ends the episode (official ACP)."""
    return (env.scene[asset_cfg.name].data.projected_gravity_b.torch[:, 2] > limit) & is_goal_env(env)


def goal_upper_body_contact(
    env: ManagerBasedRLEnv, sensor_cfg: SceneEntityCfg, threshold: float = 50.0
) -> torch.Tensor:
    """Goal-env failure: a ``sensor_cfg`` body (the upper body) pushes on the terrain with more than ``threshold`` N.

    Reads the sensor's force matrix, so it must be filtered to the terrain (self-contacts do not count)."""
    sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    force = sensor.data.force_matrix_w.torch[:, sensor_cfg.body_ids].sum(dim=-2).norm(dim=-1)
    return (force > threshold).any(dim=-1) & is_goal_env(env)


def goal_no_progress(
    env: ManagerBasedRLEnv, command_name: str = "goal_reaching", timeout_s: float = float("inf")
) -> torch.Tensor:
    """Goal-env failure: the goal distance has not improved for ``timeout_s`` (infinite: never)."""
    cmd: GoalReachingCommand = env.command_manager.get_term(command_name)
    return (cmd.time_since_progress_s > timeout_s) & (~cmd.reached) & is_goal_env(env)


# -- rewards (paper Table 3 goal terms) ---------------------------------------------------------


def move2goal(
    env: ManagerBasedRLEnv,
    command_name: str = "goal_reaching",
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    v_max: float = 2.0,
) -> torch.Tensor:
    """``(1 - g_xy) g_v + g_xy g_z``: moving horizontally toward the goal (``v > 0.1``, speed at most the terrain's
    ``v_max``) until within the success radius, then moving vertically toward ``z_goal`` or within 0.2 m of it."""
    cmd: GoalReachingCommand = env.command_manager.get_term(command_name)
    robot: Articulation = env.scene[asset_cfg.name]
    root_pos = robot.data.root_pos_w.torch
    root_vel = robot.data.root_lin_vel_w.torch
    diff_xy = cmd.goal_pos_w[:, :2] - root_pos[:, :2]
    d_g = diff_xy.norm(dim=-1)
    dir_xy = diff_xy / d_g.clamp_min(1e-6).unsqueeze(-1)
    vel_xy = root_vel[:, :2]
    v_toward = (vel_xy * dir_xy).sum(dim=-1)
    g_xy = (d_g < cmd.cfg.success_radius).float()
    g_v = ((v_toward > 0.1) & (vel_xy.norm(dim=-1) <= cmd.speed_limit(v_max))).float()
    dz = cmd.goal_pos_w[:, 2] - root_pos[:, 2]
    v_z = root_vel[:, 2]
    g_z = ((v_z * torch.sign(dz) > 0.1) | (dz.abs() < 0.2)).float()
    return (1.0 - g_xy) * g_v + g_xy * g_z


def standatgoal(
    env: ManagerBasedRLEnv,
    sensor_cfg: SceneEntityCfg,
    command_name: str = "goal_reaching",
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    contact_threshold: float = 1.0,
) -> torch.Tensor:
    """``g_xy g_h g_psi exp(-(d_foot + d_tilt + d_q) / 3)``; ``d_foot`` is the fraction of the feet
    (``sensor_cfg`` bodies) without measured contact (force above ``contact_threshold`` N in the sensor history)."""
    cmd: GoalReachingCommand = env.command_manager.get_term(command_name)
    robot: Articulation = env.scene[asset_cfg.name]
    sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    d_psi = math_utils.wrap_to_pi(cmd.goal_heading - heading(robot.data.root_quat_w.torch)).abs()
    g_xy = (cmd.dist_xy < cmd.cfg.success_radius).float()
    g_h = (cmd.delta_z.abs() < 0.2).float()
    g_psi = (d_psi < 0.5).float()

    forces = sensor.data.net_forces_w_history.torch[:, :, sensor_cfg.body_ids]
    in_contact = forces.norm(dim=-1).max(dim=1).values > contact_threshold
    d_foot = 1.0 - in_contact.float().mean(dim=-1)
    d_tilt = robot.data.projected_gravity_b.torch[:, :2].square().sum(dim=-1)
    d_q = (robot.data.joint_pos.torch - robot.data.default_joint_pos.torch).abs().mean(dim=-1)
    return g_xy * g_h * g_psi * torch.exp(-(d_foot + d_tilt + d_q) / 3.0)


def goal_flat_orientation(
    env: ManagerBasedRLEnv, command_name: str = "goal_reaching", asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")
) -> torch.Tensor:
    """``T_ori |g_xy|^2`` of the gravity in the base frame."""
    cmd: GoalReachingCommand = env.command_manager.get_term(command_name)
    pg_sq = env.scene[asset_cfg.name].data.projected_gravity_b.torch[:, :2].square().sum(dim=-1)
    return cmd.terrain_mask("T_ori") * pg_sq


def goal_stumbling(
    env: ManagerBasedRLEnv, sensor_cfg: SceneEntityCfg, command_name: str = "goal_reaching"
) -> torch.Tensor:
    """``T_st sum_f 1[F_xy^max > 1.1 F_z^max + 1]`` over the feet (``sensor_cfg`` bodies) and the sensor history."""
    cmd: GoalReachingCommand = env.command_manager.get_term(command_name)
    sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    forces = sensor.data.net_forces_w_history.torch[:, :, sensor_cfg.body_ids, :]  # (N, H, F, 3)
    f_xy_max = forces[..., :2].norm(dim=-1).max(dim=1).values
    f_z_max = forces[..., 2].abs().max(dim=1).values
    stumbled = (f_xy_max > 1.1 * f_z_max + 1.0).float().sum(dim=-1)
    return cmd.terrain_mask("T_st") * stumbled


def goal_slippage(
    env: ManagerBasedRLEnv,
    sensor_cfg: SceneEntityCfg,
    asset_cfg: SceneEntityCfg,
    command_name: str = "goal_reaching",
    contact_time_threshold: float = 0.026,
    vel_threshold: float = 0.5,
) -> torch.Tensor:
    """``T_sl sum_f 1[t_contact > 0.026] 1[|v_f,xy| > 0.5]`` over the feet (same bodies in both cfgs)."""
    cmd: GoalReachingCommand = env.command_manager.get_term(command_name)
    sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    robot: Articulation = env.scene[asset_cfg.name]
    contact_time = sensor.data.current_contact_time.torch[:, sensor_cfg.body_ids]
    foot_vel = robot.data.body_lin_vel_w.torch[:, asset_cfg.body_ids, :2].norm(dim=-1)
    slipped = ((contact_time > contact_time_threshold) & (foot_vel > vel_threshold)).float().sum(dim=-1)
    return cmd.terrain_mask("T_sl") * slipped


def goal_ang_vel_xy(
    env: ManagerBasedRLEnv, command_name: str = "goal_reaching", asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")
) -> torch.Tensor:
    """``T_omega |omega_xy|^2`` of the base angular velocity."""
    cmd: GoalReachingCommand = env.command_manager.get_term(command_name)
    ang_sq = env.scene[asset_cfg.name].data.root_ang_vel_b.torch[:, :2].square().sum(dim=-1)
    return cmd.terrain_mask("T_omega") * ang_sq


# -- curriculum ---------------------------------------------------------------------------------


class GoalTerrainLevels(ManagerTermBase):
    """Per-env procedural terrain level curriculum (ACP paper).

    After each goal-env episode:
      ``s <- (1 - ema_alpha) * s + ema_alpha * I_success``
      promote if ``success and s > promote_threshold`` (random level above the top)
      demote if ``not success and min_qualifying_dist > demote_distance``
    """

    def __init__(self, cfg: CurriculumTermCfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        self.success_ema = torch.zeros(env.num_envs, device=env.device)

    def __call__(
        self,
        env: ManagerBasedRLEnv,
        env_ids: Sequence[int] | torch.Tensor | slice,
        command_name: str = "goal_reaching",
        ema_alpha: float = 0.2,
        promote_threshold: float = 0.5,
        demote_distance: float = 1.0,
        reset_ema_on_level_change: bool = True,
    ) -> dict[str, float]:
        ids = torch.arange(env.num_envs, device=env.device)[env_ids]
        goal_mask = is_goal_env(env)
        goal_ids = ids[goal_mask[ids]]
        goal_ids = goal_ids[env.episode_length_buf[goal_ids] > 0]  # startup resets played no episode
        cmd: GoalReachingCommand = env.command_manager.get_term(command_name)
        if goal_ids.numel() > 0:
            success = cmd.reached[goal_ids] & (~env.termination_manager.terminated[goal_ids])
            self.success_ema[goal_ids] = (1.0 - ema_alpha) * self.success_ema[goal_ids] + ema_alpha * success.float()

            promote = success & (self.success_ema[goal_ids] > promote_threshold)
            demote = (~success) & (cmd.min_qualifying_dist[goal_ids] > demote_distance)
            new_levels = cmd.terrain_level[goal_ids] + promote.long() - demote.long()
            at_top = new_levels >= cmd.num_levels
            new_levels[at_top] = torch.randint(0, cmd.num_levels, (int(at_top.sum()),), device=env.device)
            cmd.terrain_level[goal_ids] = new_levels.clamp(0, cmd.num_levels - 1)
            if reset_ema_on_level_change:
                self.success_ema[goal_ids[promote | demote]] = 0.0

        if not bool(goal_mask.any()):
            return {"mean_level": 0.0, "mean_success_ema": 0.0}
        return {
            "mean_level": float(cmd.terrain_level[goal_mask].float().mean()),
            "mean_success_ema": float(self.success_ema[goal_mask].mean()),
        }
