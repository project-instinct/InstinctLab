"""Instinct-RL PPO and ContactPlannerPPO runner configurations for ACP stages 1, 2, and 3 on the G1."""

from __future__ import annotations

import os
import yaml

from isaaclab.utils.configclass import configclass

from instinctlab.tasks.shadowing.perceptive.config.g1.agents.instinct_rl_ppo_cfg import Conv2dHeadEncoderCfg
from instinctlab.utils.wrappers.instinct_rl import (
    InstinctRlContactPlannerPpoAlgorithmCfg,
    InstinctRlEncoderActorCriticCfg,
    InstinctRlNormalizerCfg,
    InstinctRlOnPolicyRunnerCfg,
    InstinctRlPpoAlgorithmCfg,
)


def _num_motions(metadata_yaml: str, default: int = 10) -> int:
    if not os.path.exists(metadata_yaml):
        return default
    with open(metadata_yaml) as f:
        return len(yaml.safe_load(f)["motion_files"])


# -- Stage 1: Tracker ---------------------------------------------------------------------------


@configclass
class PolicyCfg(InstinctRlEncoderActorCriticCfg):
    """Tracker MLP {512, 256, 128}, ELU (paper Supp. network architectures), on top of the depth-image CNN of the
    perceptive shadowing task."""

    init_noise_std = 1.0
    actor_hidden_dims = [512, 256, 128]
    critic_hidden_dims = [512, 256, 128]
    activation = "elu"

    encoder_configs = Conv2dHeadEncoderCfg()
    critic_encoder_configs = None


@configclass
class AlgorithmCfg(InstinctRlPpoAlgorithmCfg):
    """Stage-1 PPO settings of the paper (Table S6)."""

    class_name = "PPO"
    value_loss_coef = 1.0
    use_clipped_value_loss = True
    clip_param = 0.2
    entropy_coef = 0.006
    num_learning_epochs = 5
    num_mini_batches = 8
    learning_rate = 1e-4
    schedule = "adaptive"
    gamma = 0.99
    lam = 0.95
    desired_kl = 0.02
    max_grad_norm = 1.0


@configclass
class NormalizersCfg:
    policy: InstinctRlNormalizerCfg = InstinctRlNormalizerCfg()
    critic: InstinctRlNormalizerCfg = InstinctRlNormalizerCfg()


@configclass
class G1ACPTrackerPPORunnerCfg(InstinctRlOnPolicyRunnerCfg):
    policy: PolicyCfg = PolicyCfg()
    algorithm: AlgorithmCfg = AlgorithmCfg()
    normalizers: NormalizersCfg = NormalizersCfg()

    num_steps_per_env = 24
    max_iterations = 30000
    save_interval = 1000
    log_interval = 10
    experiment_name = "g1_acp_tracker"

    load_run = None

    def __post_init__(self):
        super().__post_init__()
        self.resume = self.load_run is not None
        self.run_name = f"_GPU{os.environ.get('CUDA_VISIBLE_DEVICES')}" if "CUDA_VISIBLE_DEVICES" in os.environ else ""


# -- Stage 2: Contact Planner -------------------------------------------------------------------


@configclass
class PlannerAlgorithmCfg(InstinctRlContactPlannerPpoAlgorithmCfg):
    """Stage-2 PPO settings (paper Table S6) and contact planner optimization (Official ACP defaults)."""

    value_loss_coef = 1.0
    use_clipped_value_loss = True
    clip_param = 0.2
    entropy_coef = 0.005
    num_learning_epochs = 5
    num_mini_batches = 8
    learning_rate = 1e-4
    schedule = "adaptive"
    gamma = 0.99
    lam = 0.95
    desired_kl = 0.01
    max_grad_norm = 1.0

    planner_class_name = "AttentionContactPlanner"
    planner_kwargs = {
        "points_xy_component": "terrain_xy",
        "points_z_component": "terrain_height",
        "context_components": ["base_ang_vel", "projected_gravity", "joint_pos", "joint_vel", "last_action", "goal"],
        "num_bodies": 9,
        "occupancy_loss_coef": 1.0,
    }
    planner_target_noise = 0.0
    planner_optimizer_kwargs = {"lr": 1e-4, "betas": (0.9, 0.999), "eps": 1e-8, "weight_decay": 0.0}
    planner_num_updates = 10
    planner_warmup_iterations = 200
    planner_init_updates = 2000
    planner_batch_size = 4096
    planner_accumulation_steps = 8
    planner_min_samples = 1000
    planner_replay_partition_capacity = 2000


@configclass
class G1ACPPlannerPPORunnerCfg(G1ACPTrackerPPORunnerCfg):
    """Stage 2, started from a stage-1 tracker checkpoint (``--load_run <stage-1 run> --checkpoint model_N.pt
    --resume``): ``add_missing_algorithm_state`` adds the fresh planner and restarts the iteration count at 0."""

    algorithm: PlannerAlgorithmCfg = PlannerAlgorithmCfg()
    ckpt_manipulator = "add_missing_algorithm_state"
    max_iterations = 10000
    experiment_name = "g1_acp_planner"

    def __post_init__(self):
        super().__post_init__()
        from instinctlab.tasks.shadowing.acp.config.g1.acp_tracker_cfg import METADATA_YAML

        self.algorithm.planner_replay_num_partitions = _num_motions(METADATA_YAML)


# -- Stage 3: Goal-Reaching Fine-Tuning ---------------------------------------------------------


@configclass
class FinetunePolicyCfg(PolicyCfg):
    critic_obs_groups: list[str] = ["critic", "critic_goal"]


@configclass
class FinetuneNormalizersCfg:
    """Policy normalizer frozen by default (``until=0``); set ``until=None`` for ablation."""

    policy: InstinctRlNormalizerCfg = InstinctRlNormalizerCfg(until=0)
    critic: InstinctRlNormalizerCfg = InstinctRlNormalizerCfg()
    critic_goal: InstinctRlNormalizerCfg = InstinctRlNormalizerCfg()


@configclass
class FinetuneAlgorithmCfg(PlannerAlgorithmCfg):
    """Stage-3 PPO + dual episodic-quality planner replay (Official ACP defaults)."""

    entropy_coef = 0.002
    desired_kl = 0.01
    learning_rate = 1e-4
    bootstrap_time_outs = False

    # Dual critic: V_m (ref envs, adaptive lr) + V_fs (goal envs, 500-iter warmup at lr=1e-3, no value clip during warmup)
    value_mask_group = "env_type"
    critic_learning_rates = [None, 1e-3]
    critic_warmup_iterations = [0, 500]
    critic_value_clipping = [True, True]

    # Planner is loaded from stage 2: no warmup or init-update burst; keep replay on CPU to avoid VRAM bloat
    planner_warmup_iterations = 0
    planner_init_updates = 0
    planner_replay_num_partitions = None
    planner_replay_device = "cpu"
    planner_critic_targets = [("critic_goal", ("planned_contacts",))]
    planner_ref_replay_kwargs = {
        "partition_capacity": 2000,
        "eviction": "episodic_quality",
        "quality_aging_rate": 0.01,
    }
    # Per-tile partitions: NUM_PROCEDURAL_TYPES * num_rows (set in G1ACPFinetunePPORunnerCfg.__post_init__)
    planner_goal_replay_kwargs = {
        "partition_capacity": 500,
        "eviction": "episodic_quality",
        "quality_aging_rate": 0.01,
    }


@configclass
class G1ACPFinetunePPORunnerCfg(G1ACPTrackerPPORunnerCfg):
    """Stage 3, started from a stage-2 checkpoint via ``add_goal_critic``."""

    policy: FinetunePolicyCfg = FinetunePolicyCfg()
    algorithm: FinetuneAlgorithmCfg = FinetuneAlgorithmCfg()
    normalizers: FinetuneNormalizersCfg = FinetuneNormalizersCfg()
    ckpt_manipulator = "add_goal_critic"
    max_iterations = 10000
    experiment_name = "g1_acp_finetune"

    def __post_init__(self):
        super().__post_init__()
        from instinctlab.tasks.shadowing.acp.config.g1.acp_finetune_cfg import NUM_PROCEDURAL_TYPES
        from instinctlab.tasks.shadowing.acp.config.g1.acp_tracker_cfg import METADATA_YAML, _num_terrains

        self.algorithm.planner_ref_replay_kwargs = {
            **self.algorithm.planner_ref_replay_kwargs,
            "num_partitions": _num_motions(METADATA_YAML),
        }
        self.algorithm.planner_goal_replay_kwargs = {
            **self.algorithm.planner_goal_replay_kwargs,
            "num_partitions": NUM_PROCEDURAL_TYPES * _num_terrains(METADATA_YAML),
        }
