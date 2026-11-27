"""Pure-torch unit tests for ACP stage-3 components, B1-B9 / S2.1-S3.6 fixes, and checkpoint/config parity.

Runs on CPU without launching Isaac Sim.
"""

from __future__ import annotations

import math
import os
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import trimesh
import yaml

from instinctlab.motion_reference.motion_files.terrain_motion import TerrainMotion
from instinctlab.tasks.shadowing.acp import goal_reaching, procedural_terrains, rollout_utils
from instinctlab.tasks.shadowing.acp.hindsight_labeler import (
    BUFFER_KEYS,
    PARTITION_KEYS,
    QUALITY_KEYS,
    SAMPLE_KEYS,
    HindsightContactLabeler,
    HindsightContactLabelerCfg,
)
from instinctlab.terrains.trimesh.mesh_terrains_cfg import MotionMatchedTerrainCfg


# -- L1: TerrainMotion.match_scene ignores non-motion-matched columns ---------------------------


def test_l1_match_scene_skips_non_motion_matched_tiles():
    motion = TerrainMotion.__new__(TerrainMotion)
    motion.yaml_data = {"terrains": [{"terrain_id": 0}, {"terrain_id": 1}]}
    motion._all_motion_terrain_ids = torch.tensor([0, 1], dtype=torch.long)
    motion.cfg = SimpleNamespace(max_origins_per_motion=4)
    motion._all_motion_origins_in_scene = torch.full((2, 4, 3), float("nan"))
    motion._all_motion_num_selectable_origins = torch.zeros(2, dtype=torch.int)

    # 2 rows x 4 cols: cols 0-1 are MotionMatchedTerrainCfg, cols 2-3 are procedural
    origins = torch.zeros(2, 4, 3)
    for r in range(2):
        for c in range(4):
            origins[r, c] = torch.tensor([float(r), float(c), 0.0])

    sub_cfgs = []
    for r in range(2):
        diff = (r + 0.1) / 2.0
        for c in range(4):
            if c < 2:
                cfg = MotionMatchedTerrainCfg(metadata_yaml="dummy.yaml")
                cfg.difficulty = diff
            else:
                cfg = SimpleNamespace(difficulty=diff)
            sub_cfgs.append(cfg)

    scene = SimpleNamespace(terrain=SimpleNamespace(terrain_origins=origins, subterrain_specific_cfgs=sub_cfgs))
    motion.match_scene(scene)

    assert int(motion._all_motion_num_selectable_origins[0]) == 2
    assert int(motion._all_motion_num_selectable_origins[1]) == 2
    for t in range(2):
        matched_y = motion._all_motion_origins_in_scene[t, :2, 1]
        assert set(matched_y.tolist()) == {0.0, 1.0}


# -- B2: runtime goal_env_fraction & goal encoding ----------------------------------------------


def test_b2_encode_goal_b_and_runtime_goal_env_fraction():
    root_pos = torch.tensor([[0.0, 0.0, 0.78], [0.0, 0.0, 0.78]])
    root_quat = torch.tensor([[1.0, 0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]])  # yaw = 0
    # env 0: 2 m ahead (> r=0.5 -> unit vector [1, 0]); env 1: 0.25 m ahead (< r=0.5 -> [0.5, 0])
    goal_pos = torch.tensor([[2.0, 0.0, 0.78], [0.25, 0.0, 0.78]])
    goal_heading = torch.tensor([0.0, 0.5])
    encoded = goal_reaching.encode_goal_b(root_pos, root_quat, goal_pos, goal_heading, goal_radius=0.5)
    torch.testing.assert_close(encoded[0], torch.tensor([1.0, 0.0, 0.0]), atol=1e-5, rtol=0)
    torch.testing.assert_close(encoded[1], torch.tensor([0.5, 0.0, 0.5]), atol=1e-5, rtol=0)

    # B2: goal_env_fraction is read at runtime so overriding num_envs or goal_env_fraction takes effect immediately
    env = SimpleNamespace(num_envs=8, device=torch.device("cpu"), cfg=SimpleNamespace(goal_env_fraction=0.25))
    assert goal_reaching.num_goal_envs(env) == 2
    assert goal_reaching.is_goal_env(env).tolist() == [False] * 6 + [True, True]
    one_hot = goal_reaching.env_type_obs(env)
    assert one_hot.shape == (8, 2)
    assert one_hot[0].tolist() == [1.0, 0.0] and one_hot[7].tolist() == [0.0, 1.0]

    env.num_envs = 10
    env.cfg.goal_env_fraction = 0.5
    assert goal_reaching.num_goal_envs(env) == 5
    assert goal_reaching.is_goal_env(env).tolist() == [False] * 5 + [True] * 5

    # Stage 1 / 2 env cfgs without goal_env_fraction have 0 goal envs
    ref_only = SimpleNamespace(num_envs=4, device=torch.device("cpu"), cfg=SimpleNamespace())
    assert goal_reaching.num_goal_envs(ref_only) == 0
    assert goal_reaching.is_goal_env(ref_only).tolist() == [False] * 4


# -- B1 / S3.3: dataset terrain masks incl. dataset_climbs & dataset_steps ----------------------


def test_b1_s3_3_terrain_masks_cover_dataset_climbs_and_steps():
    from instinctlab.tasks.shadowing.acp.config.g1.acp_finetune_cfg import _procedural_sub_terrains

    subs = _procedural_sub_terrains()
    names = list(subs.keys())
    table, v_max = goal_reaching.terrain_mask_table(names, goal_reaching.DEFAULT_TERRAIN_MASKS, device="cpu")

    # dataset_climbs & box_* are whole-body climbing terrains -> all style masks 0.0
    for wb in ("dataset_climbs", "box_ascent", "box_descent", "box_up_down"):
        idx = names.index(wb)
        for key in goal_reaching.TERRAIN_MASK_KEYS:
            assert table[key][idx].item() == 0.0, f"{wb} should disable {key}"

    # dataset_steps & foot-dominant terrains -> all style masks 1.0
    for foot in ("dataset_steps", "stairs_up", "stairs_down", "walled_stairs", "slope_rough", "gaps"):
        idx = names.index(foot)
        for key in goal_reaching.TERRAIN_MASK_KEYS:
            assert table[key][idx].item() == 1.0, f"{foot} should enable {key}"

    # stairs cap v_max at 0.8 m/s; others leave v_max as NaN (fall back to reward default)
    for stairs in ("stairs_up", "stairs_down", "walled_stairs"):
        assert v_max[names.index(stairs)].item() == pytest.approx(0.8)
    assert torch.isnan(v_max[names.index("dataset_climbs")])
    assert torch.isnan(v_max[names.index("dataset_steps")])

    # Missing terrain raises KeyError (no silent fallback)
    with pytest.raises(KeyError, match="unknown_terrain"):
        goal_reaching.terrain_mask_table(["stairs_up", "unknown_terrain"], goal_reaching.DEFAULT_TERRAIN_MASKS, "cpu")

    # move2goal respects terrain speed limits when use_terrain_masks=True and disables them when False
    cmd = goal_reaching.GoalReachingCommand.__new__(goal_reaching.GoalReachingCommand)
    cmd._env = SimpleNamespace(num_envs=2, device=torch.device("cpu"))
    cmd.cfg = goal_reaching.GoalReachingCommandCfg(use_terrain_masks=True)
    cmd.goal_pos_w = torch.tensor([[3.0, 0.0, 0.84], [3.0, 0.0, 0.84]])
    cmd.terrain_type = torch.tensor([0, 1], dtype=torch.long)
    cmd._terrain_masks, cmd._terrain_v_max = goal_reaching.terrain_mask_table(
        ["stairs_up", "dataset_climbs"], goal_reaching.DEFAULT_TERRAIN_MASKS, "cpu"
    )
    robot = SimpleNamespace(
        data=SimpleNamespace(
            root_pos_w=SimpleNamespace(torch=torch.zeros(2, 3)),
            root_lin_vel_w=SimpleNamespace(torch=torch.tensor([[0.9, 0.0, 0.0], [0.9, 0.0, 0.0]])),
        )
    )
    env = SimpleNamespace(
        num_envs=2,
        device=torch.device("cpu"),
        scene={"robot": robot},
        command_manager=SimpleNamespace(get_term=lambda name: cmd),
    )
    # stairs_up caps v_max=0.8 -> 0.9 m/s gets 0.0; dataset_climbs uses default v_max=1.0 -> gets 1.0
    assert goal_reaching.move2goal(env, "goal_reaching", v_max=1.0).tolist() == [0.0, 1.0]
    cmd.cfg.use_terrain_masks = False
    assert goal_reaching.move2goal(env, "goal_reaching", v_max=1.0).tolist() == [1.0, 1.0]


# -- S3.4: standatgoal d_foot non-contact fraction ----------------------------------------------


class _FakeScene(dict):
    def __init__(self, entities: dict, sensors: dict):
        super().__init__(entities)
        self.sensors = sensors


def test_s3_4_standatgoal_d_foot_non_contact_fraction():
    """S3.4 + Paper Table 2: d_foot is non-contact foot fraction; d_tilt is |g_xy|^2 = 1 - g_z^2."""
    n = 4
    cmd = SimpleNamespace(
        dist_xy=torch.zeros(n),
        delta_z=torch.zeros(n),
        goal_heading=torch.zeros(n),
        cfg=SimpleNamespace(success_radius=0.5),
    )
    pg = torch.tensor(
        [
            [0.0, 0.0, -1.0],
            [0.0, 0.0, -1.0],
            [0.0, 0.0, -1.0],
            [0.6, 0.0, -0.8],  # |g_xy|^2 = 0.36 (not norm 0.6)
        ]
    )
    robot = SimpleNamespace(
        data=SimpleNamespace(
            root_quat_w=SimpleNamespace(torch=torch.tensor([[1.0, 0.0, 0.0, 0.0]] * n)),
            projected_gravity_b=SimpleNamespace(torch=pg),
            joint_pos=SimpleNamespace(torch=torch.zeros(n, 4)),
            default_joint_pos=SimpleNamespace(torch=torch.zeros(n, 4)),
        )
    )
    # (N=4, H=2, F=2, 3): env 0 & 3 both feet > 1N; env 1 left foot > 1N only; env 2 neither foot > 1N
    forces = torch.zeros(n, 2, 2, 3)
    forces[0, 1, 0, 2] = 50.0
    forces[0, 1, 1, 2] = 50.0
    forces[1, 0, 0, 2] = 50.0
    forces[3, 1, 0, 2] = 50.0
    forces[3, 1, 1, 2] = 50.0
    sensor = SimpleNamespace(data=SimpleNamespace(net_forces_w_history=SimpleNamespace(torch=forces)))
    env = SimpleNamespace(
        scene=_FakeScene({"robot": robot}, {"contact_forces": sensor}),
        command_manager=SimpleNamespace(get_term=lambda name: cmd),
    )
    sensor_cfg = SimpleNamespace(name="contact_forces", body_ids=[0, 1])
    asset_cfg = SimpleNamespace(name="robot")
    rew = goal_reaching.standatgoal(env, sensor_cfg=sensor_cfg, asset_cfg=asset_cfg, contact_threshold=1.0)
    expected = torch.tensor([1.0, math.exp(-0.5 / 3.0), math.exp(-1.0 / 3.0), math.exp(-0.36 / 3.0)])
    torch.testing.assert_close(rew, expected, atol=1e-5, rtol=0)


def test_for_env_type_resolves_scene_entity_cfg_with_slice_ids_once():
    """for_env_type resolves SceneEntityCfg whose initial body_ids is slice(None), and caches resolution."""
    from isaaclab.managers import SceneEntityCfg

    cfg = SceneEntityCfg("robot", body_names=["torso_link"])
    assert isinstance(cfg.body_ids, slice)
    calls = []

    def _fake_resolve(scene):
        calls.append(scene)
        cfg.body_ids = [0]

    cfg.resolve = _fake_resolve
    env = SimpleNamespace(
        num_envs=4,
        device=torch.device("cpu"),
        cfg=SimpleNamespace(goal_env_fraction=0.5),
        scene={"robot": object()},
    )
    out1 = goal_reaching.for_env_type(
        env, func=lambda e, asset_cfg: torch.ones(e.num_envs, dtype=torch.bool), goal=False, func_params={"asset_cfg": cfg}
    )
    out2 = goal_reaching.for_env_type(
        env, func=lambda e, asset_cfg: torch.ones(e.num_envs, dtype=torch.bool), goal=False, func_params={"asset_cfg": cfg}
    )
    assert len(calls) == 1
    assert cfg.body_ids == [0]
    assert out1.tolist() == [True, True, False, False]
    assert out2.tolist() == [True, True, False, False]


# -- S3.4: goal_inverted (proj_g.z > 0.2) and goal_upper_body_contact (> 50 N) -----------------


def test_s3_4_goal_inverted_and_upper_body_contact_terminations():
    # 4 envs: 0, 1 = ref envs; 2, 3 = goal envs
    pg = torch.tensor(
        [
            [0.0, 0.0, 0.9],  # ref env inverted -> must NOT trigger goal_inverted
            [0.0, 0.0, -1.0],
            [0.0, 0.0, 0.19],  # goal env tilted but <= 0.2 -> False
            [0.0, 0.0, 0.25],  # goal env > 0.2 -> True
        ]
    )
    # force_matrix_w: (N=4, B=1, F=1, 3)
    fm = torch.zeros(4, 1, 1, 3)
    fm[0, 0, 0, 2] = 80.0  # ref env > 50 N -> must NOT trigger
    fm[2, 0, 0, 2] = 49.0  # goal env <= 50 N -> False
    fm[3, 0, 0, 2] = 51.0  # goal env > 50 N -> True
    robot = SimpleNamespace(data=SimpleNamespace(projected_gravity_b=SimpleNamespace(torch=pg)))
    sensor = SimpleNamespace(data=SimpleNamespace(force_matrix_w=SimpleNamespace(torch=fm)))
    env = SimpleNamespace(
        num_envs=4,
        device=torch.device("cpu"),
        cfg=SimpleNamespace(goal_env_fraction=0.5),
        scene=_FakeScene({"robot": robot}, {"contact_forces": sensor}),
    )
    assert goal_reaching.goal_inverted(env, asset_cfg=SimpleNamespace(name="robot"), limit=0.2).tolist() == [
        False,
        False,
        False,
        True,
    ]
    assert goal_reaching.goal_upper_body_contact(
        env, sensor_cfg=SimpleNamespace(name="contact_forces", body_ids=[0]), threshold=50.0
    ).tolist() == [False, False, False, True]


# -- L6: GoalTerrainLevels curriculum -----------------------------------------------------------


def test_l6_goal_terrain_levels_promote_and_demote():
    cmd = SimpleNamespace(
        num_levels=10,
        terrain_level=torch.tensor([0, 0, 2, 2], dtype=torch.long),
        reached=torch.tensor([False, False, True, False]),
        min_qualifying_dist=torch.tensor([5.0, 5.0, 0.1, 2.5]),
    )
    env = SimpleNamespace(
        num_envs=4,
        device=torch.device("cpu"),
        cfg=SimpleNamespace(goal_env_fraction=0.5),  # envs 2, 3 are goal envs
        episode_length_buf=torch.tensor([10, 10, 10, 10], dtype=torch.long),
        command_manager=SimpleNamespace(get_term=lambda name: cmd),
        termination_manager=SimpleNamespace(terminated=torch.tensor([False, False, False, True])),
    )
    curr = goal_reaching.GoalTerrainLevels(cfg=SimpleNamespace(), env=env)
    env_ids = torch.tensor([2, 3], dtype=torch.long)

    # Step 1: env 2 succeeds (ema=0.2 <= 0.5 -> stay at 2); env 3 fails with dist 2.5 > 1.0 -> demote to 1
    curr(env, env_ids)
    assert cmd.terrain_level[2].item() == 2
    assert cmd.terrain_level[3].item() == 1

    # Push env 2 EMA past 0.5 (0.2 -> 0.36 -> 0.488 -> 0.5904 -> promote to 3!)
    for _ in range(3):
        curr(env, torch.tensor([2], dtype=torch.long))
    assert cmd.terrain_level[2].item() == 3


# -- L7: dual_buffer labeler + EpisodicQualityReplayBuffer cross-repo contract ------------------


def test_l7_labeler_dual_buffer_and_episodic_quality_replay_contract():
    from instinct_rl.storage.replay_storage import EpisodicQualityReplayBuffer, TensorSpec

    cfg = HindsightContactLabelerCfg(
        body_names=["left_ankle_roll_link"],
        min_gap_steps=0,
        min_contact_steps=2,
        horizon_s=0.4,
        max_recorded_steps=20,
        num_slots=4,
        partition_samples=True,
        dual_buffer=True,
    )
    labeler = HindsightContactLabeler(cfg, num_envs=2, obs_size=4, step_dt=0.05, device="cpu")
    expected_keys = set(SAMPLE_KEYS + PARTITION_KEYS + QUALITY_KEYS + BUFFER_KEYS)
    assert set(labeler.sample_keys) == expected_keys
    empty = labeler.pop_samples()
    assert set(empty.keys()) == expected_keys
    assert empty["buffer_id"].shape == (0,) and empty["quality"].shape == (0,) and empty["episode_id"].shape == (0,)

    labeler.start_episodes(torch.tensor([0, 1]), eligible=torch.tensor([True, True]))
    for t in range(10):
        obs = torch.full((2, 4), float(t))
        contact = torch.tensor([[t >= 4], [t >= 4]])
        body_pos = torch.zeros(2, 1, 3)
        root_pos = torch.zeros(2, 3)
        root_yaw = torch.zeros(2)
        work = torch.tensor([1.0, 2.0])
        labeler.record(obs, contact, body_pos, root_pos, root_yaw, positive_work=work)

    labeler.finish_episodes(
        env_ids=torch.tensor([0, 1]),
        episode_length=torch.tensor([10, 10]),
        admitted=torch.tensor([True, True]),
        partition=torch.tensor([7, 12]),
        group=torch.tensor([1, 2]),
        cut_length=torch.tensor([-1, 4]),
        quality_denom=torch.tensor([1.0, 4.0]),
        buffer_id=torch.tensor([0, 1]),
    )
    samples = labeler.pop_samples()
    assert samples["planner_obs"].shape == (15, 4)
    assert (samples["buffer_id"] == 0).sum().item() == 10
    assert (samples["buffer_id"] == 1).sum().item() == 5
    # Env 1 quality = -(5 steps * 2.0 work) / max(4.0, 0.5) = -2.5
    goal_mask = samples["buffer_id"] == 1
    torch.testing.assert_close(samples["quality"][goal_mask], torch.full((5,), -2.5))

    # Cross-repo check: samples route directly into EpisodicQualityReplayBuffer for both ref & goal replays
    specs = {
        "planner_obs": TensorSpec((4,)),
        "target_pos": TensorSpec((1, 3)),
        "target_valid": TensorSpec((1,), torch.bool),
    }
    ref_buf = EpisodicQualityReplayBuffer(num_partitions=16, partition_capacity=50, specs=specs, quality_aging_rate=0.01)
    goal_buf = EpisodicQualityReplayBuffer(num_partitions=16, partition_capacity=50, specs=specs, quality_aging_rate=0.01)
    ref_keys = SAMPLE_KEYS + ref_buf.extra_keys
    goal_keys = SAMPLE_KEYS + goal_buf.extra_keys
    assert ref_buf.add({k: samples[k][~goal_mask] for k in ref_keys}) == 10
    assert goal_buf.add({k: samples[k][goal_mask] for k in goal_keys}) == 5
    assert len(ref_buf) == 10 and len(goal_buf) == 5


# -- L2: procedural terrains & surface_height ---------------------------------------------------


def test_l2_procedural_terrains_directional_1m_high_platform_and_surface_height():
    from instinctlab.tasks.shadowing.acp.config.g1.acp_finetune_cfg import _procedural_sub_terrains

    subs = _procedural_sub_terrains()
    assert len(subs) == 12
    assert "dataset_steps" in subs and "dataset_climbs" in subs
    for name, cfg in subs.items():
        cfg.size = (14.0, 12.0)
        assert cfg.terrain_name == name
        if name.startswith("dataset_") and not os.path.exists(os.path.expanduser(cfg.metadata_yaml)):
            continue
        for diff in (0.0, 1.0):
            meshes, origin = cfg.function(diff, cfg)
            merged = trimesh.util.concatenate(meshes)
            assert len(merged.faces) < 500, f"{name} has too many faces: {len(merged.faces)}"
            assert origin.shape == (3,)
            if not name.startswith("dataset_"):
                assert abs(origin[0] - (7.0 - 2.2)) < 1e-6  # x_local = -2.2 m start platform
            if name in ("box_ascent", "box_descent", "box_up_down") and diff == 1.0:
                assert merged.bounds[1, 2] == pytest.approx(1.0, abs=1e-4)

    # surface_height on a raised box mesh
    box = procedural_terrains._box(0.0, 2.0, 0.0, 2.0, 0.0, 0.75)
    assert procedural_terrains.surface_height(box, np.array([1.0, 1.0])) == pytest.approx(0.75)
    assert procedural_terrains.surface_height(box, np.array([5.0, 5.0])) == pytest.approx(0.0)


# -- Config parity, inheritance (max_contact_data_count_per_prim=8) & runner cfgs ---------------


def test_config_parity_inheritance_and_runner_cfgs(tmp_path, monkeypatch):
    from instinct_rl.storage.replay_storage import EpisodicQualityReplayBuffer, TensorSpec

    from instinctlab.assets.unitree_g1 import G1_29DOF_POLICY_JOINT_ORDER_V1
    from instinctlab.tasks.shadowing.acp.config.g1 import acp_finetune_cfg, acp_planner_cfg, acp_tracker_cfg
    from instinctlab.tasks.shadowing.acp.config.g1.agents import instinct_rl_ppo_cfg

    # Provide a synthetic metadata.yaml so env/runner cfgs instantiate without the dataset on disk
    meta_path = tmp_path / "metadata_php.yaml"
    meta_path.write_text(
        yaml.safe_dump(
            {
                "terrains": [{"terrain_id": i, "terrain_file": f"t{i}.stl"} for i in range(10)],
                "motion_files": [
                    {"terrain_id": i % 10, "motion_file": f"clip_{i}.npz", "weight": 1.0} for i in range(196)
                ],
            }
        )
    )
    monkeypatch.setattr(acp_tracker_cfg, "METADATA_YAML", str(meta_path))
    monkeypatch.setattr(acp_finetune_cfg, "METADATA_YAML", str(meta_path))

    # Stage 1 tracker env cfg: checkpoint-compatible observation layout, 9 contact bodies, 5-step history, joint order
    tracker_env = acp_tracker_cfg.G1ACPTrackerEnvCfg()
    assert acp_tracker_cfg.CONTACT_BODIES == [
        "left_ankle_roll_link",
        "right_ankle_roll_link",
        "left_knee_link",
        "right_knee_link",
        "left_wrist_yaw_link",
        "right_wrist_yaw_link",
        "left_elbow_link",
        "right_elbow_link",
        "pelvis",
    ]
    from isaaclab.managers import ObservationTermCfg as ObsTermCfg

    policy_terms = [k for k, v in vars(tracker_env.observations.policy).items() if isinstance(v, ObsTermCfg)]
    assert policy_terms == [
        "base_ang_vel",
        "projected_gravity",
        "joint_pos",
        "joint_vel",
        "last_action",
        "depth_image",
        "contact_targets",
        "goal",
    ]
    critic_terms = [k for k, v in vars(tracker_env.observations.critic).items() if isinstance(v, ObsTermCfg)]
    assert critic_terms == [
        "base_ang_vel",
        "projected_gravity",
        "joint_pos",
        "joint_vel",
        "last_action",
        "base_lin_vel",
        "height_scan",
        "planner_height_scan",
        "contact_targets",
        "goal",
        "reference_contacts",
        "joint_pos_ref",
        "joint_vel_ref",
        "position_ref",
        "rotation_ref",
        "link_pos",
        "link_rot",
    ]
    for prop_term in ("base_ang_vel", "projected_gravity", "joint_pos", "joint_vel", "last_action"):
        assert getattr(tracker_env.observations.policy, prop_term).history_length == 5
        assert getattr(tracker_env.observations.critic, prop_term).history_length == 5

    # Stage 2 planner env cfg: max_contact_data_count_per_prim=8, contact_point=True, distinct SceneEntityCfg
    planner_env = acp_planner_cfg.G1ACPPlannerEnvCfg()
    assert planner_env.scene.contact_forces.track_contact_points is True
    assert planner_env.scene.contact_forces.max_contact_data_count_per_prim == 8
    assert planner_env.contact_labeler.contact_point is True
    assert planner_env.contact_labeler.partition_samples is True
    assert planner_env.observations.contact_source.planner_gate.params["per_episode"] is True
    assert planner_env.terminations.base_pos_too_far.params["vel_scale"] == 0.5
    assert planner_env.observations.planner.joint_pos.params["asset_cfg"].joint_names == list(
        G1_29DOF_POLICY_JOINT_ORDER_V1
    )
    assert (
        planner_env.observations.planner.joint_pos.params["asset_cfg"]
        is not planner_env.observations.planner.joint_vel.params["asset_cfg"]
    )

    # Stage 3 finetune env cfg: inherits max_contact_data_count_per_prim=8, runtime goal_env_fraction, masks on
    finetune_env = acp_finetune_cfg.G1ACPFinetuneEnvCfg()
    assert finetune_env.scene.contact_forces.track_contact_points is True
    assert finetune_env.scene.contact_forces.max_contact_data_count_per_prim == 8
    assert finetune_env.goal_env_fraction == 0.5
    assert finetune_env.rewards.goal_rewards.move2goal.params["v_max"] == 2.0
    assert finetune_env.commands.goal_reaching.use_terrain_masks is True
    assert finetune_env.contact_labeler.dual_buffer is True
    assert finetune_env.contact_labeler.num_slots >= finetune_env.scene.num_envs
    assert finetune_env.contact_labeler.goal_admission_requires_no_termination is False
    assert finetune_env.terminations.base_pos_too_far.params["func_params"]["vel_scale"] == 0.5
    assert "vel_scale" not in finetune_env.terminations.base_pos_too_far.params
    assert finetune_env.terminations.goal_inverted.params["limit"] == 0.2
    assert finetune_env.terminations.goal_upper_body_contact.params["threshold"] == 50.0
    assert (
        finetune_env.observations.critic_goal.joint_pos.params["asset_cfg"]
        is not finetune_env.observations.critic_goal.joint_vel.params["asset_cfg"]
    )
    # HookHand URDF wired across Stage 1, Stage 2, and Stage 3 without mutating POPSICLE_CFG
    from instinctlab.assets.unitree_g1 import G1_29DOF_TORSOBASE_HOOKHAND_CFG, G1_29DOF_TORSOBASE_POPSICLE_CFG

    assert G1_29DOF_TORSOBASE_POPSICLE_CFG.spawn.asset_path.endswith("g1_29dof_torsobase_popsicle.urdf")
    assert G1_29DOF_TORSOBASE_HOOKHAND_CFG.spawn.asset_path.endswith("g1_29dof_torsobase_hookHand.urdf")
    assert os.path.isfile(G1_29DOF_TORSOBASE_HOOKHAND_CFG.spawn.asset_path)
    for stage_cfg in (tracker_env, planner_env, finetune_env):
        assert stage_cfg.scene.robot.spawn.asset_path.endswith("g1_29dof_torsobase_hookHand.urdf")
        assert stage_cfg.scene.motion_reference.robot_model_path.endswith("g1_29dof_torsobase_hookHand.urdf")
    # All three PLAY configs attach backend_viewers (resolving to viser on ovphysx)
    from instinctlab.tasks.utils.backends import select_backend

    for play_cls in (
        acp_tracker_cfg.G1ACPTrackerEnvCfg_PLAY,
        acp_planner_cfg.G1ACPPlannerEnvCfg_PLAY,
        acp_finetune_cfg.G1ACPFinetuneEnvCfg_PLAY,
    ):
        resolved = select_backend(play_cls(), "ovphysx")
        assert [v.backend.visualizer_type for v in resolved.sim.visualizer_cfgs] == ["viser"]

    # Runner cfgs: Official ACP defaults for Stages 1, 2, 3
    s1_runner = instinct_rl_ppo_cfg.G1ACPTrackerPPORunnerCfg()
    assert s1_runner.algorithm.class_name == "PPO"
    assert s1_runner.algorithm.bootstrap_time_outs is True

    s2_runner = instinct_rl_ppo_cfg.G1ACPPlannerPPORunnerCfg()
    assert s2_runner.algorithm.class_name == "ContactPlannerPPO"
    assert s2_runner.algorithm.planner_kwargs["context_components"] == [
        "base_ang_vel",
        "projected_gravity",
        "joint_pos",
        "joint_vel",
        "last_action",
        "goal",
    ]
    assert s2_runner.algorithm.planner_kwargs["occupancy_loss_coef"] == 1.0
    assert s2_runner.algorithm.planner_target_noise == 0.0
    assert s2_runner.algorithm.planner_warmup_iterations == 200
    assert s2_runner.algorithm.planner_init_updates == 2000
    assert s2_runner.algorithm.planner_replay_num_partitions == 196
    assert s2_runner.ckpt_manipulator == "add_missing_algorithm_state"

    s3_runner = instinct_rl_ppo_cfg.G1ACPFinetunePPORunnerCfg()
    assert s3_runner.algorithm.bootstrap_time_outs is False
    assert s3_runner.algorithm.planner_replay_num_partitions is None
    assert s3_runner.algorithm.planner_replay_device == "cpu"
    assert s3_runner.algorithm.planner_warmup_iterations == 0
    assert s3_runner.algorithm.planner_init_updates == 0
    assert s3_runner.algorithm.critic_learning_rates == [None, 1e-3]
    assert s3_runner.algorithm.critic_warmup_iterations == [0, 500]
    assert s3_runner.policy.critic_obs_groups == ["critic", "critic_goal"]
    assert s3_runner.normalizers.policy.until == 0
    assert s3_runner.ckpt_manipulator == "add_goal_critic"
    ref_kw = dict(s3_runner.algorithm.planner_ref_replay_kwargs)
    goal_kw = dict(s3_runner.algorithm.planner_goal_replay_kwargs)
    assert ref_kw == {
        "num_partitions": 196,
        "partition_capacity": 2000,
        "eviction": "episodic_quality",
        "quality_aging_rate": 0.01,
    }
    assert goal_kw == {
        "num_partitions": 120,
        "partition_capacity": 500,
        "eviction": "episodic_quality",
        "quality_aging_rate": 0.01,
    }
    # Verify both kwargs dicts instantiate EpisodicQualityReplayBuffer cleanly
    specs = {"planner_obs": TensorSpec((4,))}
    for kw in (ref_kw, goal_kw):
        kw_copy = dict(kw)
        assert kw_copy.pop("eviction") == "episodic_quality"
        buf = EpisodicQualityReplayBuffer(specs=specs, device="cpu", **kw_copy)
        assert buf.quality_aging_rate == pytest.approx(0.01)


def test_blocker1_goal_replay_num_partitions_with_nondefault_num_rows(tmp_path, monkeypatch):
    """Blocker #1: per-tile replay_partition stays strictly below num_partitions when num_rows != NUM_TERRAIN_LEVELS."""
    from instinctlab.tasks.shadowing.acp.config.g1 import acp_finetune_cfg, acp_tracker_cfg
    from instinctlab.tasks.shadowing.acp.config.g1.agents import instinct_rl_ppo_cfg

    num_rows = 25
    assert num_rows != acp_finetune_cfg.NUM_TERRAIN_LEVELS
    meta_path = tmp_path / "metadata_25.yaml"
    meta_path.write_text(
        yaml.safe_dump(
            {
                "terrains": [{"terrain_id": i, "terrain_file": f"t{i}.stl"} for i in range(num_rows)],
                "motion_files": [
                    {"terrain_id": i % num_rows, "motion_file": f"clip_{i}.npz", "weight": 1.0} for i in range(50)
                ],
            }
        )
    )
    monkeypatch.setattr(acp_tracker_cfg, "METADATA_YAML", str(meta_path))
    monkeypatch.setattr(acp_finetune_cfg, "METADATA_YAML", str(meta_path))

    runner = instinct_rl_ppo_cfg.G1ACPFinetunePPORunnerCfg()
    num_partitions = runner.algorithm.planner_goal_replay_kwargs["num_partitions"]
    assert num_partitions == acp_finetune_cfg.NUM_PROCEDURAL_TYPES * num_rows
    assert runner.algorithm.planner_goal_replay_kwargs["partition_capacity"] == 500
    assert runner.algorithm.planner_replay_device == "cpu"

    # Simulate GoalReachingCommand across every (terrain_type, tile_row) pair
    cmd = goal_reaching.GoalReachingCommand.__new__(goal_reaching.GoalReachingCommand)
    cmd.num_rows = num_rows
    types = torch.arange(acp_finetune_cfg.NUM_PROCEDURAL_TYPES).repeat_interleave(num_rows)
    rows = torch.arange(num_rows).repeat(acp_finetune_cfg.NUM_PROCEDURAL_TYPES)
    cmd.terrain_type = types
    cmd.tile_row = rows
    assert int(cmd.replay_partition.max()) < num_partitions
    assert int(cmd.replay_partition.max()) == num_partitions - 1
    assert int(cmd.replay_partition.min()) == 0

    # Also verify graceful fallback when METADATA_YAML does not exist on disk
    missing_path = str(tmp_path / "does_not_exist.yaml")
    monkeypatch.setattr(acp_tracker_cfg, "METADATA_YAML", missing_path)
    monkeypatch.setattr(acp_finetune_cfg, "METADATA_YAML", missing_path)
    assert acp_tracker_cfg._num_terrains(missing_path) == 10
    assert instinct_rl_ppo_cfg._num_motions(missing_path) == 10
    assert instinct_rl_ppo_cfg.G1ACPFinetunePPORunnerCfg().algorithm.planner_goal_replay_kwargs["num_partitions"] == 120


def test_rollout_utils_planner_step():
    feedback_received = {}

    class _FakeAlg:
        def compose_policy_obs(self, obs, extra_obs, target_noise: bool):
            assert target_noise is False
            return obs * 2.0

        def get_policy_feedback(self):
            return {"planned_contacts": torch.ones(2, 9, 3)}

        actor_critic = SimpleNamespace(act_inference=lambda x: x + 1.0)

    class _FakeEnv:
        def set_policy_feedback(self, fb):
            feedback_received.update(fb)

        def step(self, actions):
            return actions, torch.zeros(2), torch.zeros(2), {"observations": {}}

    runner = SimpleNamespace(alg=_FakeAlg(), device="cpu", normalizers={"policy": lambda x: x + 3.0})
    assert rollout_utils.has_planner(runner) is True
    assert rollout_utils.has_planner(SimpleNamespace(alg=object())) is False
    out_obs, _, _, _ = rollout_utils.planner_step(
        runner, _FakeEnv(), torch.zeros(2, 4), {"observations": {"planner": torch.zeros(2, 4)}}
    )
    # (0 + 3) * 2 + 1 = 7
    torch.testing.assert_close(out_obs, torch.full((2, 4), 7.0))
    assert "planned_contacts" in feedback_received


# -- Regression tests for confirmed ACP fixes ---------------------------------------------------


def test_directional_slope_terrain_is_continuous_watertight_ramp():
    """directional_slope_terrain produces a continuous watertight inclined ramp (no staircase steps)."""
    cfg = procedural_terrains.DirectionalSlopeTerrainCfg(
        size=(14.0, 12.0), slope_range=(0.04, 0.35), roughness_range=(0.0, 0.04)
    )
    # Difficulty 0.0: rough=0.0 -> strictly linear inclined ramp with zero steps
    meshes0, origin0 = procedural_terrains.directional_slope_terrain(0.0, cfg)
    ramp0 = meshes0[1]
    assert ramp0.is_watertight
    assert ramp0.is_winding_consistent
    assert ramp0.volume > 0.0
    merged0 = trimesh.util.concatenate(meshes0)
    x0 = 7.0 - 1.5
    ramp_len = 3.2
    total_h0 = ramp_len * math.tan(0.04)
    for frac in (0.0, 0.25, 0.5, 0.75, 1.0):
        x = x0 + frac * ramp_len
        h = procedural_terrains.surface_height(merged0, np.array([x, 6.0]))
        assert h == pytest.approx(frac * total_h0, abs=1e-4)
    # Interior ramp top faces must all be tilted (not flat horizontal stair treads or vertical risers)
    top_centroids_x = ramp0.triangles_center[:, 0]
    top_normals = ramp0.face_normals
    interior_top = (top_centroids_x > x0 + 1e-3) & (top_centroids_x < x0 + ramp_len - 1e-3) & (top_normals[:, 2] > 0.1)
    assert interior_top.any()
    assert (top_normals[interior_top, 0] < -0.02).all(), "ramp top faces should tilt upward in +x"

    # Difficulty 1.0: rough=0.04 -> watertight, monotonically bounded around the linear ramp
    meshes1, _ = procedural_terrains.directional_slope_terrain(1.0, cfg)
    ramp1 = meshes1[1]
    assert ramp1.is_watertight
    assert ramp1.is_winding_consistent
    assert ramp1.volume > 0.0
    total_h1 = ramp_len * math.tan(0.35)
    for frac in (0.2, 0.5, 0.8):
        x = x0 + frac * ramp_len
        h = procedural_terrains.surface_height(trimesh.util.concatenate(meshes1), np.array([x, 6.0]))
        assert abs(h - frac * total_h1) <= 0.045


def test_dataset_goal_terrain_raycasts_origin_z_on_shifted_mesh(tmp_path):
    """dataset_goal_terrain shifts border to z=0 and raycasts the shifted mesh at start_xy for origin[2]."""
    # Build a terrain mesh with border at z=2.0 and an elevated start platform at (-2.0, 0.0) with z=2.6
    base = procedural_terrains._box(-7.0, 7.0, -6.0, 6.0, 1.8, 2.0)
    platform = procedural_terrains._box(-3.0, -1.0, -1.0, 1.0, 2.0, 2.6)
    mesh = trimesh.util.concatenate([base, platform])
    terrain_path = tmp_path / "terrain.stl"
    mesh.export(terrain_path)

    motion_path = tmp_path / "php-motions-low-climb-76-v1" / "clip0.npz"
    motion_path.parent.mkdir(parents=True)
    np.savez(motion_path, base_pos_w=np.array([[-2.0, 0.0, 3.4]]))

    meta_path = tmp_path / "metadata.yaml"
    meta_path.write_text(
        yaml.safe_dump(
            {
                "terrains": [{"terrain_id": 0, "terrain_file": "terrain.stl"}],
                "motion_files": [{"terrain_id": 0, "motion_file": "php-motions-low-climb-76-v1/clip0.npz"}],
            }
        )
    )
    cfg = procedural_terrains.DatasetGoalTerrainCfg(
        size=(14.0, 12.0),
        terrain_name="dataset_climbs",
        path=str(tmp_path),
        metadata_yaml=str(meta_path),
        categories=["php-motions-low-climb-76-v1"],
    )
    meshes, origin = procedural_terrains.dataset_goal_terrain(0.0, cfg)
    # After shifting by -border_height (~-2.0), start platform top is ~0.6 (definitely not -2.0 underground!)
    expected_z = procedural_terrains.surface_height(meshes[0], origin[:2])
    assert origin[2] == pytest.approx(expected_z, abs=1e-5)
    assert origin[2] > 0.4, f"expected elevated platform height > 0.4, got {origin[2]}"


def test_flat_patch_sampling_x_and_z_ranges_never_sample_pit_floors():
    """Real Isaac Lab find_flat_patches lands on intended far landings / box tops and never on pit floors."""
    from isaaclab.terrains.utils import find_flat_patches
    from isaaclab.utils.warp import convert_to_warp_mesh

    from instinctlab.tasks.shadowing.acp.config.g1.acp_finetune_cfg import _procedural_sub_terrains

    subs = _procedural_sub_terrains()
    size = (14.0, 12.0)
    for name, cfg in subs.items():
        if name.startswith("dataset_"):
            continue
        cfg.size = size
        patch_cfg = cfg.flat_patch_sampling["target"]
        for diff in (0.0, 1.0):
            meshes, origin = cfg.function(diff, cfg)
            mesh = trimesh.util.concatenate(meshes)
            # Mirror TerrainGenerator._get_terrain_mesh centering transform
            tf = np.eye(4)
            tf[0:2, -1] = (-size[0] * 0.5, -size[1] * 0.5)
            mesh.apply_transform(tf)
            centered_origin = origin + tf[:3, -1]

            wp_mesh = convert_to_warp_mesh(mesh.vertices, mesh.faces, device="cpu")
            # find_flat_patches returns offsets relative to centered_origin
            offsets = find_flat_patches(
                wp_mesh=wp_mesh,
                origin=centered_origin,
                num_patches=patch_cfg.num_patches,
                patch_radius=patch_cfg.patch_radius,
                x_range=patch_cfg.x_range,
                y_range=patch_cfg.y_range,
                z_range=patch_cfg.z_range,
                max_height_diff=patch_cfg.max_height_diff,
            )
            pts_tile = offsets + torch.tensor(centered_origin, dtype=torch.float32)
            assert pts_tile.shape == (patch_cfg.num_patches, 3)

            if name in ("gaps", "double_stones", "beam_pallets"):
                assert float(pts_tile[:, 2].min()) > -0.4, f"{name} sampled pit floor: {pts_tile[:, 2]}"
                assert torch.allclose(pts_tile[:, 2], torch.zeros_like(pts_tile[:, 2]), atol=0.05)
            if name == "box_ascent":
                expected_h = 0.15 + diff * (1.00 - 0.15)
                assert torch.allclose(pts_tile[:, 2], torch.full_like(pts_tile[:, 2], expected_h), atol=0.05)
                assert float(pts_tile[:, 0].min()) >= 0.4 - 1e-4
            if name == "box_descent":
                assert torch.allclose(pts_tile[:, 2], torch.zeros_like(pts_tile[:, 2]), atol=0.05)
                assert float(pts_tile[:, 0].min()) >= 0.4 - 1e-4
            if name in ("stairs_up", "walled_stairs"):
                expected_h = 7 * (0.05 + diff * (0.25 - 0.05))
                assert torch.allclose(pts_tile[:, 2], torch.full_like(pts_tile[:, 2], expected_h), atol=0.05)
                assert float(pts_tile[:, 0].min()) >= 1.8 - 1e-4
            if name == "stairs_down":
                assert torch.allclose(pts_tile[:, 2], torch.zeros_like(pts_tile[:, 2]), atol=0.05)
                assert float(pts_tile[:, 0].min()) >= 1.8 - 1e-4
            if name == "slope_rough":
                expected_h = 3.2 * math.tan(0.04 + diff * (0.35 - 0.04))
                assert torch.allclose(pts_tile[:, 2], torch.full_like(pts_tile[:, 2], expected_h), atol=0.05)
                assert float(pts_tile[:, 0].min()) >= 1.8 - 1e-4


def test_move2goal_gz_gating():
    """When inside success_radius horizontally, move2goal uses g_z = ((v_z * sign(dz) > 0.1) | (|dz| < 0.2))."""
    n = 6
    cmd = goal_reaching.GoalReachingCommand.__new__(goal_reaching.GoalReachingCommand)
    cmd._env = SimpleNamespace(num_envs=n, device=torch.device("cpu"))
    cmd.cfg = goal_reaching.GoalReachingCommandCfg(use_terrain_masks=False, success_radius=0.5)
    # All 6 envs are horizontally within success_radius (dx=0.1 < 0.5)
    cmd.goal_pos_w = torch.tensor(
        [
            [0.1, 0.0, 1.5],  # dz = +0.5, v_z = 0.0  -> g_z = 0.0
            [0.1, 0.0, 1.5],  # dz = +0.5, v_z = +0.2 -> g_z = 1.0
            [0.1, 0.0, 1.5],  # dz = +0.5, v_z = -0.3 -> g_z = 0.0 (wrong direction)
            [0.1, 0.0, 0.5],  # dz = -0.5, v_z = -0.2 -> g_z = 1.0 (moving down toward lower goal)
            [0.1, 0.0, 0.5],  # dz = -0.5, v_z = +0.2 -> g_z = 0.0 (moving up away from lower goal)
            [0.1, 0.0, 1.15],  # dz = +0.15 (|dz| < 0.2), v_z = 0.0 -> g_z = 1.0
        ]
    )
    root_pos = torch.tensor([[0.0, 0.0, 1.0]] * n)
    root_vel = torch.tensor(
        [
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 0.2],
            [0.0, 0.0, -0.3],
            [0.0, 0.0, -0.2],
            [0.0, 0.0, 0.2],
            [0.0, 0.0, 0.0],
        ]
    )
    robot = SimpleNamespace(
        data=SimpleNamespace(
            root_pos_w=SimpleNamespace(torch=root_pos),
            root_lin_vel_w=SimpleNamespace(torch=root_vel),
        )
    )
    env = SimpleNamespace(
        num_envs=n,
        device=torch.device("cpu"),
        scene={"robot": robot},
        command_manager=SimpleNamespace(get_term=lambda name: cmd),
    )
    rew = goal_reaching.move2goal(env, "goal_reaching", v_max=2.0)
    assert rew.tolist() == [0.0, 1.0, 0.0, 1.0, 0.0, 1.0]


def test_cut_step_requires_qualifying_height():
    """GoalReachingCommand.cut_step only latches when both d_xy < cut_radius AND |dz| < z_tolerance."""
    n = 2
    robot_pos = torch.tensor([[0.0, 0.0, 0.5], [0.0, 0.0, 1.0]])  # env 0 = ref, env 1 = goal
    robot = SimpleNamespace(data=SimpleNamespace(root_pos_w=SimpleNamespace(torch=robot_pos)))
    env = SimpleNamespace(
        num_envs=n,
        device=torch.device("cpu"),
        step_dt=0.02,
        cfg=SimpleNamespace(goal_env_fraction=0.5),
        episode_length_buf=torch.tensor([10, 10], dtype=torch.long),
    )
    cmd = goal_reaching.GoalReachingCommand.__new__(goal_reaching.GoalReachingCommand)
    cmd._env = env
    cmd.robot = robot
    cmd.cfg = goal_reaching.GoalReachingCommandCfg(cut_radius=0.2, success_radius=0.5, z_tolerance=0.1)
    cmd.goal_pos_w = torch.tensor([[0.05, 0.0, 0.5], [0.05, 0.0, 1.5]])  # env 1: d_xy=0.05 < 0.2, |dz|=0.5 >= 0.1
    cmd.min_qualifying_dist = torch.full((n,), float("inf"))
    cmd.reached = torch.zeros(n, dtype=torch.bool)
    cmd.cut_step = torch.full((n,), -1, dtype=torch.long)
    cmd.best_dist_xy = torch.full((n,), float("inf"))
    cmd.time_since_progress_s = torch.zeros(n)

    # Step 10: horizontally inside cut_radius, but height wrong -> must NOT latch
    cmd.update_progress()
    assert cmd.cut_step[1].item() == -1
    assert not cmd.reached[1].item()

    # Step 25: robot reaches goal height (|dz|=0.05 < 0.1) -> latches cut_step = 25
    env.episode_length_buf[:] = 25
    robot_pos[1, 2] = 1.45
    cmd.update_progress()
    assert cmd.cut_step[1].item() == 25
    assert cmd.reached[1].item()

    # Step 30: cut_step stays latched at 25
    env.episode_length_buf[:] = 30
    cmd.update_progress()
    assert cmd.cut_step[1].item() == 25


def test_hindsight_labeler_no_goal_env_starvation():
    """With num_slots=2100 for 2100 envs (1050 ref + 1050 goal), every goal env is recorded with zero starvation."""
    num_envs = 2100
    cfg = HindsightContactLabelerCfg(
        body_names=["left_ankle_roll_link"],
        min_gap_steps=0,
        min_contact_steps=2,
        horizon_s=0.1,
        max_recorded_steps=8,
        num_slots=2100,
        dual_buffer=True,
    )
    labeler = HindsightContactLabeler(cfg, num_envs=num_envs, obs_size=2, step_dt=0.02, device="cpu")
    env_ids = torch.arange(num_envs)
    labeler.start_episodes(env_ids, torch.ones(num_envs, dtype=torch.bool))
    assert labeler.num_recording == num_envs
    assert labeler.stats["unrecorded_episodes"] == 0
    # Every goal env [1050..2099] has a valid slot
    assert bool((labeler.env_slot[1050:] >= 0).all())


def test_eval_stage3_no_aliasing_and_fixed_quotas():
    """eval_stage3.py covers all 12x10 (type, level) pairs without gcd(12,10) aliasing and uses fixed per-env quotas."""
    import importlib.util

    repo_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.realpath(__file__)))))
    script_path = os.path.join(repo_root, "scripts", "acp", "eval_stage3.py")
    spec = importlib.util.spec_from_file_location("eval_stage3", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    num_envs = 240  # 120 ref + 120 goal
    goal_mask = torch.arange(num_envs) >= 120
    terrain_type = torch.zeros(num_envs, dtype=torch.long)
    terrain_level = torch.zeros(num_envs, dtype=torch.long)

    mod.assign_eval_terrains(terrain_type, terrain_level, goal_mask, num_types=12, num_levels=10, level=-1)
    pairs = set(zip(terrain_type[goal_mask].tolist(), terrain_level[goal_mask].tolist()))
    assert len(pairs) == 120, f"expected all 12x10=120 (type, level) pairs, got {len(pairs)}"

    # Fixed quotas prevent fast-failure survivor bias
    quotas = mod.compute_env_episode_quotas(goal_mask, num_episodes=200, episodes_per_env=None)
    assert (quotas[goal_mask] == 2).all()
    assert (quotas[~goal_mask] == 1).all()
    explicit = mod.compute_env_episode_quotas(goal_mask, num_episodes=200, episodes_per_env=3)
    assert (explicit == 3).all()

    # disable_eval_randomization clears corruption and reset pose/yaw/joint noise
    from instinctlab.tasks.shadowing.acp.config.g1.acp_finetune_cfg import G1ACPFinetuneEnvCfg

    cfg = G1ACPFinetuneEnvCfg()
    mod.disable_eval_randomization(cfg)
    assert cfg.observations.policy.enable_corruption is False
    assert cfg.observations.planner.enable_corruption is False
    assert cfg.events.reset_robot.params["randomize_pose_range"] == {"x": (0.0, 0.0), "y": (0.0, 0.0), "z": (0.0, 0.0)}
    assert cfg.events.reset_robot.params["randomize_joint_pos_range"] == (0.0, 0.0)
    assert cfg.events.reset_goal.params["pos_z_range"] == (0.0, 0.0)
    assert cfg.events.reset_goal.params["yaw_range"] == (0.0, 0.0)
    assert cfg.events.reset_goal.params["joint_pos_range"] == (0.0, 0.0)
