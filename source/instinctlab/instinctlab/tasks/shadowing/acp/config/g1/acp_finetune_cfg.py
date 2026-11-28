"""ACP stage 3 for the G1: goal-reaching RL fine-tuning on procedural terrains mixed with reference-following envs.

Starts from a stage-2 checkpoint via ``ckpt_manipulator = "add_goal_critic"`` and inherits the stage-2 task (same
policy, critic and planner observation layout; terrain contact-point labels with 8 contact points per body):

- ``goal_env_fraction`` of the envs (the last ones, counted at runtime) reach goals on procedural tiles, the others
  follow their reference clips from phase 0;
- mixed terrain: 2 ``motion_matched`` columns + ``NUM_PROCEDURAL_TYPES`` procedural columns with ``"target"`` flat
  patches on the far side of the obstacle;
- planner targets throughout (``planner_gate = 1``), reference-contact rewards removed, ``track_planned_contact``
  weight 1.5 in both reward groups;
- two reward groups (``rewards`` -> V_m, ``goal_rewards`` -> V_fs) dispatched by ``env_type``; the goal style
  rewards carry the per-terrain masks of ``goal_reaching.DEFAULT_TERRAIN_MASKS``
  (``env.commands.goal_reaching.use_terrain_masks``);
- goal-env failures: near-inverted base (``g_z > 0.2``), torso contact with the terrain above 50 N, leaving the tile;
  15 s time-out (not bootstrapped, see the runner cfg); ``goal_no_progress`` is off (infinite timeout);
- hindsight labels of reference and goal episodes into two replays (``dual_buffer``); goal episodes are admitted
  when they came within 0.5 m and 0.1 m of the goal, cut at 0.2 m, and partitioned per procedural tile.
"""

from __future__ import annotations

import os

import isaaclab.envs.mdp as mdp
from isaaclab.managers import CurriculumTermCfg
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationGroupCfg as ObsGroupCfg
from isaaclab.managers import ObservationTermCfg as ObsTermCfg
from isaaclab.managers import RewardTermCfg as RewTermCfg
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTermCfg
from isaaclab.terrains import FlatPatchSamplingCfg
from isaaclab.utils.configclass import configclass
from isaaclab.utils.noise import UniformNoiseCfg

import instinctlab.envs.mdp as instinct_mdp
from instinctlab.assets.unitree_g1 import G1_29DOF_POLICY_JOINT_ORDER_V1
from instinctlab.managers import MultiRewardCfg
from instinctlab.tasks.shadowing.acp import contact_schedule, goal_reaching, planner_handoff, procedural_terrains
from instinctlab.tasks.shadowing.supermimic.config.g1.supermimic_rewards_cfg import (
    PAPER_HEIGHT_THRESHOLD,
    PAPER_TILT_THRESHOLD,
)
from instinctlab.utils.config import set_cfg_joint_order

from .acp_planner_cfg import ACPPlannerObservationsCfg, ACPPlannerRewardsCfg, G1ACPPlannerEnvCfg
from .acp_tracker_cfg import (
    CONTACT_BODIES,
    METADATA_YAML,
    MOTION_FOLDER,
    ACPCommandCfg,
    _acp_play_visualizer_cfgs,
)

NUM_PROCEDURAL_TYPES = 12
NUM_TERRAIN_LEVELS = 10
FOOT_BODIES = ["left_ankle_roll_link", "right_ankle_roll_link"]
UPPER_BODIES = ["torso_link"]
"""Bodies whose terrain contact ends a goal episode (the torso-rooted G1's base; its head is part of the torso link).
The pelvis is a contact body of the planner (sitting on an obstacle) and does not end it."""
# Isolate terrain cache per (MASTER_PORT, LOCAL_RANK) so concurrent DDP ranks and parallel containers
# sharing ~/.cache/instinctlab never race on non-atomic mesh/origin cache writes.
TERRAIN_CACHE_DIR = os.path.join(
    os.environ.get("XDG_CACHE_HOME", os.path.expanduser("~/.cache")),
    "instinctlab",
    f"acp_finetune_terrain_p{os.environ.get('MASTER_PORT', '0')}_r{os.environ.get('LOCAL_RANK', '0')}",
)


def _procedural_sub_terrains() -> dict:
    """The ``NUM_PROCEDURAL_TYPES`` goal-reaching terrains: two dataset-mesh terrains and ten directional trimesh
    terrains (ACP's Stage-3 groups).

    Every directional tile spawns at ``x_local = -2.2`` m facing ``+x`` and samples ``"target"`` flat patches on the
    far-side landing platform beyond the obstacle. ``box_ascent``, ``box_descent`` and ``box_up_down`` scale up to
    1.0 m high platforms for whole-body climbing.
    """
    prop = 1.0 / (2 + NUM_PROCEDURAL_TYPES)
    # Note: isaaclab.terrains.utils.find_flat_patches adds origin to (x_range, y_range, z_range).
    # Directional tiles place origin at x_local = -2.2 m after tile centering, so adding +2.2 to x_range
    # targets the intended tile coordinates on the far landing / box top; z_range excludes pit floors (z <= -0.5).
    far_landing = {
        "target": FlatPatchSamplingCfg(
            num_patches=12,
            patch_radius=[0.10, 0.20],
            max_height_diff=0.05,
            x_range=(4.0, 6.4),
            y_range=(-1.8, 1.8),
            z_range=(-0.4, 2.5),
        ),
    }
    far_landing_down = {
        "target": FlatPatchSamplingCfg(
            num_patches=12,
            patch_radius=[0.10, 0.20],
            max_height_diff=0.05,
            x_range=(4.0, 6.4),
            y_range=(-1.8, 1.8),
            z_range=(-2.5, 0.2),
        ),
    }
    walled_landing = {
        "target": FlatPatchSamplingCfg(
            num_patches=12,
            patch_radius=[0.10, 0.20],
            max_height_diff=0.05,
            x_range=(4.0, 6.4),
            y_range=(-0.6, 0.6),
            z_range=(-0.4, 2.5),
        ),
    }
    box_landing = {
        "target": FlatPatchSamplingCfg(
            num_patches=12,
            patch_radius=[0.10, 0.20],
            max_height_diff=0.05,
            x_range=(2.6, 5.2),
            y_range=(-1.8, 1.8),
            z_range=(-0.4, 2.0),
        ),
    }
    box_descent_landing = {
        "target": FlatPatchSamplingCfg(
            num_patches=12,
            patch_radius=[0.10, 0.20],
            max_height_diff=0.05,
            x_range=(2.6, 5.2),
            y_range=(-1.8, 1.8),
            z_range=(-1.5, 0.2),
        ),
    }
    dataset_landing = {
        "target": FlatPatchSamplingCfg(
            num_patches=12,
            patch_radius=[0.10, 0.20],
            max_height_diff=0.05,
            x_range=(0.5, 4.5),
            y_range=(-3.5, 3.5),
            z_range=(-2.0, 2.5),
        ),
    }
    sub_terrains = {
        # Real training-dataset meshes used as pure goal-reaching RL terrains (no reference motion)
        "dataset_steps": procedural_terrains.DatasetGoalTerrainCfg(
            proportion=prop,
            terrain_name="dataset_steps",
            path=MOTION_FOLDER,
            metadata_yaml=METADATA_YAML,
            categories=["php-motions-low-step-v1", "php-motions-high-step-v1"],
            flat_patch_sampling=dataset_landing,
        ),
        "dataset_climbs": procedural_terrains.DatasetGoalTerrainCfg(
            proportion=prop,
            terrain_name="dataset_climbs",
            path=MOTION_FOLDER,
            metadata_yaml=METADATA_YAML,
            categories=["php-motions-low-climb-76-v1", "php-motions-high-climb-76-v1"],
            flat_patch_sampling=dataset_landing,
        ),
        # Dense foot
        "stairs_up": procedural_terrains.DirectionalStairsTerrainCfg(
            proportion=prop,
            terrain_name="stairs_up",
            step_height_range=(0.05, 0.25),
            step_width=0.35,
            num_steps=7,
            descending=False,
            flat_patch_sampling=far_landing,
        ),
        "stairs_down": procedural_terrains.DirectionalStairsTerrainCfg(
            proportion=prop,
            terrain_name="stairs_down",
            step_height_range=(0.05, 0.25),
            step_width=0.35,
            num_steps=7,
            descending=True,
            flat_patch_sampling=far_landing_down,
        ),
        "walled_stairs": procedural_terrains.DirectionalStairsTerrainCfg(
            proportion=prop,
            terrain_name="walled_stairs",
            step_height_range=(0.05, 0.25),
            step_width=0.35,
            num_steps=7,
            descending=False,
            walled=True,
            corridor_width=2.0,
            flat_patch_sampling=walled_landing,
        ),
        "slope_rough": procedural_terrains.DirectionalSlopeTerrainCfg(
            proportion=prop,
            terrain_name="slope_rough",
            slope_range=(0.04, 0.35),
            roughness_range=(0.0, 0.04),
            flat_patch_sampling=far_landing,
        ),
        # Dense whole-body (up to 1.0 m high platforms for arms+legs climbing)
        "box_ascent": procedural_terrains.HighPlatformTerrainCfg(
            proportion=prop,
            terrain_name="box_ascent",
            height_range=(0.15, 1.00),
            mode="ascent",
            flat_patch_sampling=box_landing,
        ),
        "box_descent": procedural_terrains.HighPlatformTerrainCfg(
            proportion=prop,
            terrain_name="box_descent",
            height_range=(0.15, 1.00),
            mode="descent",
            flat_patch_sampling=box_descent_landing,
        ),
        "box_up_down": procedural_terrains.HighPlatformTerrainCfg(
            proportion=prop,
            terrain_name="box_up_down",
            height_range=(0.15, 1.00),
            mode="up_down",
            box_length=2.0,
            flat_patch_sampling=far_landing,
        ),
        # Sparse foot (exact trimesh)
        "gaps": procedural_terrains.DirectionalGapTerrainCfg(
            proportion=prop,
            terrain_name="gaps",
            gap_width_range=(0.15, 0.70),
            gap_depth=1.0,
            flat_patch_sampling=box_landing,
        ),
        "double_stones": procedural_terrains.DoubleStonesTerrainCfg(
            proportion=prop,
            terrain_name="double_stones",
            stone_gap_range=(0.12, 0.42),
            stone_size_range=(0.35, 0.55),
            flat_patch_sampling=far_landing,
        ),
        "beam_pallets": procedural_terrains.BeamAndPalletsTerrainCfg(
            proportion=prop,
            terrain_name="beam_pallets",
            beam_width_range=(0.25, 0.60),
            slat_depth_range=(0.16, 0.30),
            slat_gap_range=(0.10, 0.28),
            flat_patch_sampling=far_landing,
        ),
    }
    return sub_terrains


@configclass
class ACPFinetuneCommandCfg(ACPCommandCfg):
    goal_reaching: goal_reaching.GoalReachingCommandCfg = goal_reaching.GoalReachingCommandCfg(
        num_levels=NUM_TERRAIN_LEVELS,
        max_init_level=0,
    )


@configclass
class ACPFinetuneObservationsCfg(ACPPlannerObservationsCfg):
    @configclass
    class CriticGoalObsCfg(ObsGroupCfg):
        """V_fs input (316 features for the 29-DoF G1). ``planned_contacts`` is overwritten with the planner's fresh
        targets by ``PlannerAlgoMixin`` (``planner_critic_targets``)."""

        base_ang_vel = ObsTermCfg(func=mdp.base_ang_vel)
        projected_gravity = ObsTermCfg(func=mdp.projected_gravity)
        joint_pos = ObsTermCfg(func=mdp.joint_pos_rel)
        joint_vel = ObsTermCfg(func=mdp.joint_vel_rel)
        last_action = ObsTermCfg(func=mdp.last_action)
        base_lin_vel = ObsTermCfg(func=mdp.base_lin_vel)
        planner_height_scan = ObsTermCfg(
            func=contact_schedule.scan_height_rel_base,
            params={"sensor_cfg": SceneEntityCfg("height_scanner")},
            clip=(-2.0, 2.0),
        )
        goal = ObsTermCfg(
            func=goal_reaching.combined_goal,
            params={"ref_command_name": "contact_schedule", "goal_command_name": "goal_reaching"},
        )
        goal_dist_xy = ObsTermCfg(func=goal_reaching.goal_dist_xy, params={"command_name": "goal_reaching"})
        goal_delta_z = ObsTermCfg(func=goal_reaching.goal_delta_z, params={"command_name": "goal_reaching"})
        normalized_time = ObsTermCfg(
            func=goal_reaching.goal_normalized_time, params={"command_name": "goal_reaching"}
        )
        planned_contacts = ObsTermCfg(
            func=goal_reaching.planned_contacts_obs, params={"num_bodies": len(CONTACT_BODIES)}
        )

        def __post_init__(self):
            self.enable_corruption = False
            self.concatenate_terms = False

    @configclass
    class EnvTypeObsCfg(ObsGroupCfg):
        env_type = ObsTermCfg(func=goal_reaching.env_type_obs)

        def __post_init__(self):
            self.enable_corruption = False
            self.concatenate_terms = False

    critic_goal: CriticGoalObsCfg = CriticGoalObsCfg()
    env_type: EnvTypeObsCfg = EnvTypeObsCfg()


@configclass
class ACPFinetuneRefRewardsCfg(ACPPlannerRewardsCfg):
    """Reference-env rewards: the stage-2 set without the 3 reference-contact terms; track_planned_contact at 1.5."""

    contact_label = None
    contact_pos_base = None
    contact_pos_global = None


@configclass
class ACPFinetuneGoalRewardsCfg:
    """Goal-env rewards: the goal terms of paper Table 3, track_planned_contact and the shared regularization."""

    move2goal = RewTermCfg(
        func=goal_reaching.move2goal, weight=40.0, params={"command_name": "goal_reaching", "v_max": 2.0}
    )
    standatgoal = RewTermCfg(
        func=goal_reaching.standatgoal,
        weight=20.0,
        params={
            "command_name": "goal_reaching",
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=FOOT_BODIES, preserve_order=True),
        },
    )
    flat_orientation = RewTermCfg(
        func=goal_reaching.goal_flat_orientation, weight=-10.0, params={"command_name": "goal_reaching"}
    )
    stumbling = RewTermCfg(
        func=goal_reaching.goal_stumbling,
        weight=-10.0,
        params={
            "command_name": "goal_reaching",
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=FOOT_BODIES, preserve_order=True),
        },
    )
    slippage = RewTermCfg(
        func=goal_reaching.goal_slippage,
        weight=-10.0,
        params={
            "command_name": "goal_reaching",
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=FOOT_BODIES, preserve_order=True),
            "asset_cfg": SceneEntityCfg("robot", body_names=FOOT_BODIES, preserve_order=True),
        },
    )
    ang_vel_xy = RewTermCfg(func=goal_reaching.goal_ang_vel_xy, weight=-0.1, params={"command_name": "goal_reaching"})
    track_planned_contact = RewTermCfg(
        func=planner_handoff.track_planned_contact,
        weight=1.5,
        params={"command_name": "contact_schedule", "std": 1.0},
    )
    action_rate_l2 = RewTermCfg(func=mdp.action_rate_l2, weight=-0.1)
    joint_torques_l2 = RewTermCfg(func=mdp.joint_torques_l2, weight=-1e-5)
    applied_torque_limits = RewTermCfg(func=mdp.applied_torque_limits, weight=-1e-3)
    joint_pos_limits = RewTermCfg(func=mdp.joint_pos_limits, weight=-10.0)
    joint_vel_limits = RewTermCfg(func=mdp.joint_vel_limits, weight=-1.0, params={"soft_ratio": 0.9})


@configclass
class ACPFinetuneRewardGroupsCfg(MultiRewardCfg):
    rewards: ACPFinetuneRefRewardsCfg = ACPFinetuneRefRewardsCfg()
    goal_rewards: ACPFinetuneGoalRewardsCfg = ACPFinetuneGoalRewardsCfg()


@configclass
class ACPFinetuneTerminationsCfg:
    """The stage-2 terminations on the reference envs only, and the goal-env terminations."""

    time_out = DoneTermCfg(func=goal_reaching.for_env_type, time_out=True, params={"func": mdp.time_out, "goal": False})
    base_pos_too_far = DoneTermCfg(
        func=goal_reaching.for_env_type,
        time_out=False,
        params={
            "func": instinct_mdp.pos_far_from_ref,
            "goal": False,
            "func_params": {
                "asset_cfg": SceneEntityCfg("robot"),
                "reference_cfg": SceneEntityCfg("motion_reference"),
                "distance_threshold": PAPER_HEIGHT_THRESHOLD,
                "check_at_keyframe_threshold": -1,
                "print_reason": False,
                "height_only": True,
            },
        },
    )
    base_pg_too_far = DoneTermCfg(
        func=goal_reaching.for_env_type,
        time_out=False,
        params={
            "func": instinct_mdp.projected_gravity_far_from_ref,
            "goal": False,
            "func_params": {
                "asset_cfg": SceneEntityCfg("robot"),
                "reference_cfg": SceneEntityCfg("motion_reference"),
                "projected_gravity_threshold": PAPER_TILT_THRESHOLD,
                "check_at_keyframe_threshold": -1,
                "print_reason": False,
            },
        },
    )
    dataset_exhausted = DoneTermCfg(
        func=goal_reaching.for_env_type,
        time_out=True,
        params={
            "func": instinct_mdp.dataset_exhausted,
            "goal": False,
            "func_params": {"reference_cfg": SceneEntityCfg("motion_reference"), "print_reason": False},
        },
    )
    out_of_border = DoneTermCfg(
        func=goal_reaching.for_env_type,
        time_out=True,
        params={
            "func": instinct_mdp.terrain_out_of_bounds,
            "goal": False,
            "func_params": {"asset_cfg": SceneEntityCfg("robot"), "print_reason": False, "distance_buffer": 0.1},
        },
    )
    goal_time_out = DoneTermCfg(func=goal_reaching.goal_time_out, time_out=True, params={"max_episode_length_s": 15.0})
    goal_out_of_bounds = DoneTermCfg(
        func=goal_reaching.goal_out_of_bounds,
        time_out=False,
        params={"command_name": "goal_reaching", "margin": 0.25},
    )
    goal_inverted = DoneTermCfg(func=goal_reaching.goal_inverted, time_out=False, params={"limit": 0.2})
    goal_upper_body_contact = DoneTermCfg(
        func=goal_reaching.goal_upper_body_contact,
        time_out=False,
        params={
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=UPPER_BODIES, preserve_order=True),
            "threshold": 50.0,
        },
    )
    goal_no_progress = DoneTermCfg(
        func=goal_reaching.goal_no_progress,
        time_out=False,
        params={"command_name": "goal_reaching", "timeout_s": float("inf")},
    )
    """Off (infinite timeout); set ``params.timeout_s`` (e.g. 8.0) to end goal episodes that stop progressing."""


@configclass
class ACPFinetuneCurriculumCfg:
    goal_terrain_levels = CurriculumTermCfg(
        func=goal_reaching.GoalTerrainLevels,
        params={"command_name": "goal_reaching"},
    )


@configclass
class G1ACPFinetuneEnvCfg(G1ACPPlannerEnvCfg):
    """ACP stage-3 goal-reaching RL fine-tuning environment."""

    goal_env_fraction: float = 0.5
    """Fraction of the envs (the last ones) that reach goals on procedural tiles; read at runtime
    (``goal_reaching.is_goal_env``)."""

    commands: ACPFinetuneCommandCfg = ACPFinetuneCommandCfg()
    observations: ACPFinetuneObservationsCfg = ACPFinetuneObservationsCfg()
    rewards: ACPFinetuneRewardGroupsCfg = ACPFinetuneRewardGroupsCfg()
    terminations: ACPFinetuneTerminationsCfg = ACPFinetuneTerminationsCfg()
    curriculum: ACPFinetuneCurriculumCfg = ACPFinetuneCurriculumCfg()

    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 2100  # 2100/GPU x 4 GPUs = 8400 total (paper)

        # Reference envs start at phase 0 in stage 3
        motion = self.scene.motion_reference.motion_buffers["TerrainMotion"]
        motion.motion_start_from_middle_range = [0.0, 0.0]

        # Mixed terrain: 2 motion_matched cols + K procedural cols
        generator = self.scene.terrain.terrain_generator
        generator.sub_terrains["motion_matched"].proportion = 2.0 / (2 + NUM_PROCEDURAL_TYPES)
        generator.sub_terrains.update(_procedural_sub_terrains())
        generator.num_cols = 2 + NUM_PROCEDURAL_TYPES
        generator.seed = 42
        generator.use_cache = True
        generator.cache_dir = TERRAIN_CACHE_DIR

        # the stage-2 reference-speed relaxation of base_pos_too_far goes into the wrapped (reference-env) term
        base_pos_too_far = self.terminations.base_pos_too_far.params
        base_pos_too_far["func_params"]["vel_scale"] = base_pos_too_far.pop("vel_scale")

        # Combined goal obs in policy and planner (with the same U(-0.2, 0.2) noise)
        combined_goal_term = ObsTermCfg(
            func=goal_reaching.combined_goal,
            params={"ref_command_name": "contact_schedule", "goal_command_name": "goal_reaching"},
            noise=UniformNoiseCfg(n_min=-0.2, n_max=0.2),
        )
        self.observations.policy.goal = combined_goal_term
        self.observations.planner.goal = combined_goal_term.replace()

        # Stage 3 uses planner predictions throughout (gate = 1)
        self.observations.contact_source.planner_gate.params = {
            "start_iteration": -1,
            "ramp_iterations": 1,
            "eta_max": 1.0,
        }

        joint_order = list(G1_29DOF_POLICY_JOINT_ORDER_V1)
        self.observations.critic_goal.joint_pos.params["asset_cfg"] = set_cfg_joint_order(
            SceneEntityCfg("robot"), joint_order
        )
        self.observations.critic_goal.joint_vel.params["asset_cfg"] = set_cfg_joint_order(
            SceneEntityCfg("robot"), joint_order
        )

        # Reset event for goal envs (runs after reset_robot)
        self.events.reset_goal = EventTerm(
            func=goal_reaching.reset_goal_envs,
            mode="reset",
            params={"command_name": "goal_reaching"},
        )

        # Reference and goal labels into two replays (both with episode quality and ids)
        self.scene.contact_forces.max_contact_data_count_per_prim = 8
        self.contact_labeler.dual_buffer = True
        # >= num_envs (2100): every ref (phase 0) and goal env is eligible in stage 3, avoiding slot starvation
        self.contact_labeler.num_slots = 2100

        self.run_name = "g1ACPFinetune"


@configclass
class G1ACPFinetuneEnvCfg_PLAY(G1ACPFinetuneEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.sim.visualizer_cfgs = _acp_play_visualizer_cfgs()
        self.scene.num_envs = 32
        self.events.physics_material = None
        self.events.add_joint_default_pos = None
        self.events.base_com = None
        self.events.reset_robot.params["randomize_pose_range"] = {"x": (0.0, 0.0), "y": (0.0, 0.0), "z": (0.0, 0.0)}
        self.events.reset_robot.params["randomize_joint_pos_range"] = (0.0, 0.0)
        self.events.reset_goal.params["pos_z_range"] = (0.0, 0.0)
        self.events.reset_goal.params["yaw_range"] = (0.0, 0.0)
        self.events.reset_goal.params["joint_pos_range"] = (0.0, 0.0)
