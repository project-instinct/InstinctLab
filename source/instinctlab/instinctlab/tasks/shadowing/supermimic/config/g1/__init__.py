"""Configuration for G1 robot in the SuperMimic task."""

from instinctlab.tasks.utils.backends import register_backend_tasks

from . import agents

task_entry = "instinctlab.tasks.shadowing.supermimic.config.g1"

register_backend_tasks(
    "Instinct-SuperMimic-Plane-G1",
    env_cfg_entry_point=f"{task_entry}.supermimic_plane_cfg:G1SuperMimicEnvCfg",
    play_env_cfg_entry_point=f"{task_entry}.supermimic_plane_cfg:G1SuperMimicEnvCfg_PLAY",
    entry_point="instinctlab.envs.manager_based_rl_env:InstinctRlEnv",
    instinct_rl_cfg_entry_point=f"{agents.__name__}.supermimic_agent_cfg:G1SuperMimicRunnerCfg",
)

# PPO-Sim baseline (paper Sec. 4.1): the same task and networks, trained with BeyondMimic's PPO.
register_backend_tasks(
    "Instinct-SuperMimic-PPO-Plane-G1",
    env_cfg_entry_point=f"{task_entry}.supermimic_plane_cfg:G1SuperMimicEnvCfg",
    play_env_cfg_entry_point=f"{task_entry}.supermimic_plane_cfg:G1SuperMimicEnvCfg_PLAY",
    entry_point="instinctlab.envs.manager_based_rl_env:InstinctRlEnv",
    instinct_rl_cfg_entry_point=f"{agents.__name__}.supermimic_ppo_cfg:G1SuperMimicPPORunnerCfg",
)

# InstantTrack's learner and reset changes (github.com/Huy-Quang-Dao/instantTrack, v1.1) on the SuperMimic task.
register_backend_tasks(
    "Instinct-InstantTrack-Plane-G1",
    env_cfg_entry_point=f"{task_entry}.instanttrack_plane_cfg:G1InstantTrackEnvCfg",
    play_env_cfg_entry_point=f"{task_entry}.instanttrack_plane_cfg:G1InstantTrackEnvCfg_PLAY",
    entry_point="instinctlab.envs.manager_based_rl_env:InstinctRlEnv",
    instinct_rl_cfg_entry_point=f"{agents.__name__}.instanttrack_agent_cfg:G1InstantTrackRunnerCfg",
)
