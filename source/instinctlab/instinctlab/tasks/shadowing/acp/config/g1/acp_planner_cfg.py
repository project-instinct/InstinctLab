"""ACP stage 2 for the G1: the contact planner, trained from hindsight contact labels of the tracker's own rollouts,
takes over the tracker's contact targets.

On top of the stage-1 tracker task (``acp_tracker_cfg``, same policy and critic observations, so a stage-1
checkpoint loads):

- observation group ``planner``: the tracker's 5-step proprioception and goal (with the tracker's noise), then the
  17 x 11 points of ``height_scanner`` as (x, y) and height in the body-yaw frame (heights N(0, 0.03^2)); 1029
  features;
- observation group ``contact_source`` (N, 1): 1 = the algorithm feeds the planner's targets instead of the
  reference's, drawn per episode with probability eta_obs of the training iteration (paper Eq. S1);
- reward ``track_planned_contact`` (weight 1.5 eta_rew) and the reference-contact rewards scaled by 1 - eta_rew;
- hindsight labels (``contact_labeler``) of the episodes that start in the first 10 % of a clip and reach 90 %: the
  terrain contact point of each contact (contact sensor with up to 8 contact points per body), debounced, at most
  1000 recorded steps, partitioned by clip and terrain category for the replay of the runner cfg;
- start phase U(0, 0.98) of the clip, no foot-target dropout.

The hand-off schedules are the official ACP ones: eta_obs from iteration 200 to 1 at 1200, eta_rew from 1000 to 1 at
2000 (``ETA_*``).
"""

from isaaclab.managers import CurriculumTermCfg
from isaaclab.managers import ObservationGroupCfg as ObsGroupCfg
from isaaclab.managers import ObservationTermCfg as ObsTermCfg
from isaaclab.managers import RewardTermCfg as RewTermCfg
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils.configclass import configclass
from isaaclab.utils.noise import GaussianNoiseCfg

from instinctlab.assets.unitree_g1 import G1_29DOF_POLICY_JOINT_ORDER_V1
from instinctlab.managers import MultiRewardCfg
from instinctlab.tasks.shadowing.acp import planner_handoff
from instinctlab.tasks.shadowing.acp.hindsight_labeler import HindsightContactLabelerCfg
from instinctlab.utils.config import set_cfg_joint_order

from .acp_tracker_cfg import (
    CONTACT_BODIES,
    ACPObservationsCfg,
    ACPRewardsCfg,
    G1ACPTrackerEnvCfg,
    _acp_play_visualizer_cfgs,
)

# Hand-off schedules (paper Eq. S1, in PPO iterations of stage 2; official ACP values).
ETA_OBS_START = 200
ETA_REW_START = 1000
ETA_RAMP_ITERATIONS = 1000
REFERENCE_CONTACT_REWARDS = ["contact_label", "contact_pos_base", "contact_pos_global"]
TERRAIN_COLLIDER = "/World/ground/terrain/mesh"


@configclass
class ACPPlannerObservationsCfg(ACPObservationsCfg):
    @configclass
    class PlannerObsCfg(ACPObservationsCfg.PolicyObsCfg):
        """The tracker's proprioception and goal terms (same noise), without its depth image and contact targets,
        plus the planner scan."""

        depth_image = None
        contact_targets = None
        terrain_xy = ObsTermCfg(
            func=planner_handoff.scan_points_xy_b, params={"sensor_cfg": SceneEntityCfg("height_scanner")}
        )
        terrain_height = ObsTermCfg(
            func=planner_handoff.scan_points_height_b,
            params={"sensor_cfg": SceneEntityCfg("height_scanner")},
            noise=GaussianNoiseCfg(mean=0.0, std=0.03),
            clip=(-2.0, 2.0),
        )

    @configclass
    class ContactSourceObsCfg(ObsGroupCfg):
        planner_gate = ObsTermCfg(
            func=planner_handoff.planner_gate,
            params={
                "start_iteration": ETA_OBS_START,
                "ramp_iterations": ETA_RAMP_ITERATIONS,
                "per_episode": True,
            },
        )

        def __post_init__(self):
            self.enable_corruption = False
            self.concatenate_terms = False

    planner: PlannerObsCfg = PlannerObsCfg()
    contact_source: ContactSourceObsCfg = ContactSourceObsCfg()


@configclass
class ACPPlannerRewardsCfg(ACPRewardsCfg):
    # paper: weight 1.5 eta_rew, sigma_c = 1 m
    track_planned_contact = RewTermCfg(
        func=planner_handoff.track_planned_contact, weight=1.5, params={"command_name": "contact_schedule", "std": 1.0}
    )


@configclass
class ACPPlannerRewardGroupsCfg(MultiRewardCfg):
    rewards = ACPPlannerRewardsCfg()


@configclass
class ACPPlannerCurriculumCfg:
    contact_reward_handoff = CurriculumTermCfg(
        func=planner_handoff.RewardWeightHandoff,
        params={
            "start_iteration": ETA_REW_START,
            "ramp_iterations": ETA_RAMP_ITERATIONS,
            "reference_terms": REFERENCE_CONTACT_REWARDS,
            "planner_terms": ["track_planned_contact"],
            "group_name": "rewards",
        },
    )


@configclass
class G1ACPPlannerEnvCfg(G1ACPTrackerEnvCfg):
    observations: ACPPlannerObservationsCfg = ACPPlannerObservationsCfg()
    rewards: ACPPlannerRewardGroupsCfg = ACPPlannerRewardGroupsCfg()
    curriculum: ACPPlannerCurriculumCfg = ACPPlannerCurriculumCfg()
    contact_labeler: HindsightContactLabelerCfg = HindsightContactLabelerCfg(
        body_names=CONTACT_BODIES, contact_point=True, partition_samples=True
    )

    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 2400  # paper Table S6, per worker
        # stage-2 initial phase U(0, 0.98) of the clip (Supp. Table S2), instead of stage 1's BeyondMimic bin
        # sampling (whose curriculum term this task's curriculum replaces, so its smoothing event goes too)
        motion = self.scene.motion_reference.motion_buffers["TerrainMotion"]
        motion.motion_bin_length_s = None
        motion.env_starting_stub_sampling_strategy = "independent"
        motion.motion_start_from_middle_range = [0.0, 0.98]
        self.events.bin_fail_counter_smoothing = None
        self.commands.contact_schedule.target_dropout = 0.0
        # the hindsight labeler counts contacts with the terrain only (its collider), not self-contacts, and labels
        # the terrain contact point (up to 8 contact points per body and step)
        contact_forces = self.scene.contact_forces
        contact_forces.filter_prim_paths_expr = [TERRAIN_COLLIDER]
        contact_forces.track_contact_points = True
        contact_forces.max_contact_data_count_per_prim = 8
        joint_order = list(G1_29DOF_POLICY_JOINT_ORDER_V1)
        self.observations.planner.joint_pos.params["asset_cfg"] = set_cfg_joint_order(
            SceneEntityCfg("robot"), joint_order
        )
        self.observations.planner.joint_vel.params["asset_cfg"] = set_cfg_joint_order(
            SceneEntityCfg("robot"), joint_order
        )
        # Stage 2 has no reference clock, so relax base_pos_too_far proportionally to reference speed
        self.terminations.base_pos_too_far.params["vel_scale"] = 0.5
        self.run_name = "g1ACPPlanner"


@configclass
class G1ACPPlannerEnvCfg_PLAY(G1ACPPlannerEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.sim.visualizer_cfgs = _acp_play_visualizer_cfgs()
        self.scene.num_envs = 16
        self.events.physics_material = None
        self.events.add_joint_default_pos = None
        self.events.base_com = None
        self.events.reset_robot.params["randomize_pose_range"] = {"x": (0.0, 0.0), "y": (0.0, 0.0), "z": (0.0, 0.0)}
        self.events.reset_robot.params["randomize_joint_pos_range"] = (0.0, 0.0)
        # play with scripts/acp/play_planner.py: it runs the planner and sends its targets as policy feedback
