"""Pure-torch unit tests for :mod:`instinctlab.tasks.shadowing.acp.hindsight_labeler`,
:mod:`instinctlab.tasks.shadowing.acp.planner_handoff`, and ``pos_far_from_ref(vel_scale=...)``."""

from __future__ import annotations

import importlib
import math
import sys
import types
from types import SimpleNamespace

import pytest
import torch

from instinctlab.tasks.shadowing.acp.hindsight_labeler import (
    BUFFER_KEYS,
    PARTITION_KEYS,
    QUALITY_KEYS,
    SAMPLE_KEYS,
    HindsightContactLabeler,
    HindsightContactLabelerCfg,
    label_next_contacts,
)
from instinctlab.tasks.shadowing.acp.planner_handoff import linear_ramp

FOOTPRINT = ((-0.8, 0.8), (-0.5, 0.5))


def _trajectory(flags, body_x=None):
    """One slot, one body: contact flags (L,), body x position per step (default 0.1 * step), base at the origin."""
    num_steps = len(flags)
    contact = torch.tensor(flags, dtype=torch.bool).view(1, num_steps, 1)
    x = torch.arange(num_steps, dtype=torch.float) * 0.1 if body_x is None else torch.as_tensor(body_x)
    body_pos = torch.zeros(1, num_steps, 1, 3)
    body_pos[0, :, 0, 0] = x
    return contact, body_pos, torch.zeros(1, num_steps, 3), torch.zeros(1, num_steps)


def test_next_onset_drops_short_segments_and_respects_the_horizon():
    # segment of 2 steps at 2-3 (too short), segment of 4 steps at 6-9, segment of 3 at 12-14
    flags = [0, 0, 1, 1, 0, 0, 1, 1, 1, 1, 0, 0, 1, 1, 1, 0]
    contact, body_pos, root_pos, yaw = _trajectory(flags, body_x=torch.zeros(16))
    body_pos[0, 6, 0, 0], body_pos[0, 12, 0, 0] = 0.6, 0.7
    target, valid = label_next_contacts(contact, body_pos, root_pos, yaw, torch.tensor([16]), 5, 3, FOOTPRINT)
    # steps 1..6 see the onset at 6 (within 5 steps), step 0 does not; 7..11 see 12 (7 is 5 before 12)
    expected_valid = [False] + [True] * 6 + [True] * 6 + [False] * 3
    assert valid[0, :, 0].tolist() == expected_valid
    assert torch.allclose(target[0, 1:7, 0, 0], torch.full((6,), 0.6))
    assert torch.allclose(target[0, 7:13, 0, 0], torch.full((6,), 0.7))
    assert torch.all(target[0, ~valid[0, :, 0]] == 0)
    # with a minimum of 4 steps, the last segment (3 steps) is dropped too
    _, valid = label_next_contacts(contact, body_pos, root_pos, yaw, torch.tensor([16]), 5, 4, FOOTPRINT)
    assert valid[0, :, 0].tolist() == [False] + [True] * 6 + [False] * 9


def test_min_gap_steps_merges_split_contact_segments():
    # one stance segment from step 3..11 split by a 2-step chatter gap at steps 6..7; leading/trailing gaps stay False
    flags = [0, 0, 0, 1, 1, 1, 0, 0, 1, 1, 1, 1, 0, 0]
    contact, body_pos, root_pos, yaw = _trajectory(flags, body_x=torch.zeros(14))
    body_pos[0, 3, 0, 0], body_pos[0, 8, 0, 0] = 0.4, 0.7
    # without gap debouncing, step 8 is treated as a second onset
    _, valid_no_debounce = label_next_contacts(contact, body_pos, root_pos, yaw, torch.tensor([14]), 5, 3, FOOTPRINT)
    assert valid_no_debounce[0, :, 0].tolist() == [True] * 9 + [False] * 5
    # with min_gap_steps=3, the 2-step gap at 6..7 is bridged so only the true onset at step 3 exists
    target, valid = label_next_contacts(
        contact, body_pos, root_pos, yaw, torch.tensor([14]), 5, 3, FOOTPRINT, min_gap_steps=3
    )
    assert valid[0, :, 0].tolist() == [True] * 4 + [False] * 10
    assert torch.allclose(target[0, :4, 0, 0], torch.full((4,), 0.4))


def test_target_is_in_the_body_yaw_frame_of_each_step_and_inside_the_footprint():
    flags = [0, 0, 0, 1, 1, 1]
    contact, body_pos, root_pos, yaw = _trajectory(flags, body_x=torch.zeros(6))
    body_pos[0, 3, 0] = torch.tensor([1.0, 0.3, 0.05])
    root_pos[0, :, 0] = torch.tensor([0.0, 0.5, 0.8, 0.9, 0.9, 0.9])  # the base walks towards the contact
    yaw[0, 2] = math.pi / 2  # at step 2 the robot faces +y
    target, valid = label_next_contacts(contact, body_pos, root_pos, yaw, torch.tensor([6]), 10, 2, FOOTPRINT)
    # step 0: 1.0 m ahead (outside the 0.8 m footprint); step 1: (0.5, 0.3); step 2, facing +y: (0.3, -0.2)
    assert valid[0, :4, 0].tolist() == [False, True, True, True]
    assert torch.allclose(target[0, 1, 0], torch.tensor([0.5, 0.3, 0.05]))
    assert torch.allclose(target[0, 2, 0], torch.tensor([0.3, -0.2, 0.05]), atol=1e-6)
    # beyond the trajectory length nothing is valid
    _, valid = label_next_contacts(contact, body_pos, root_pos, yaw, torch.tensor([3]), 10, 2, FOOTPRINT)
    assert not valid.any()


def _labeler(num_envs=4, num_slots=2, max_steps=40, horizon_s=0.2, min_contact_steps=3, **cfg_kwargs):
    cfg = HindsightContactLabelerCfg(
        body_names=["a", "b"],
        num_slots=num_slots,
        max_recorded_steps=max_steps,
        horizon_s=horizon_s,
        min_contact_steps=min_contact_steps,
        **cfg_kwargs,
    )
    return HindsightContactLabeler(cfg, num_envs, obs_size=3, step_dt=0.02, device="cpu")


def _record_steps(labeler, num_steps, num_envs=4, positive_work=None):
    """Record ``num_steps`` steps; body 0 of every env pushes 5 N from step 12 on (body 1 only 0.5 N)."""
    for step in range(num_steps):
        obs = torch.stack([torch.full((3,), float(step))] * num_envs) + torch.arange(num_envs).view(-1, 1) * 100.0
        force_z = torch.zeros(num_envs, 2)
        if step >= 12:
            force_z[:, 0], force_z[:, 1] = -5.0, 0.5
        body_pos = torch.zeros(num_envs, 2, 3)
        body_pos[:, :, 0] = 0.3
        contact = force_z.abs() > labeler.cfg.force_threshold
        work = positive_work if positive_work is not None else (torch.ones(num_envs) if labeler.emit_quality else None)
        labeler.record(obs, contact, body_pos, torch.zeros(num_envs, 3), torch.zeros(num_envs), positive_work=work)


def test_admission_force_threshold_and_samples():
    labeler = _labeler()
    envs = torch.arange(4)
    # env 2 is ineligible; envs 0, 1, 3 are eligible, but only 2 slots exist -> 1 unrecorded
    labeler.start_episodes(envs, torch.tensor([True, True, False, True]))
    assert labeler.num_recording == 2 and labeler.stats["unrecorded_episodes"] == 1
    recorded_envs = labeler.slot_env.clone()
    _record_steps(labeler, 20)
    # admit the first recorded env, reject the second
    labeler.finish_episodes(recorded_envs, torch.tensor([20, 20]), torch.tensor([True, False]))
    assert labeler.stats["admitted_episodes"] == 1 and labeler.stats["rejected_episodes"] == 1
    assert labeler.num_recording == 0
    samples = labeler.pop_samples()
    assert samples["planner_obs"].shape == (20, 3) and samples["target_pos"].shape == (20, 2, 3)
    expected_obs0 = torch.arange(20.0) + float(recorded_envs[0]) * 100.0
    assert torch.equal(samples["planner_obs"][:, 0], expected_obs0)
    # body 0: onset at step 12, horizon 10 steps -> steps 2..12 have a target; body 1 never exceeds 1 N
    assert samples["target_valid"][:, 0].tolist() == [False] * 2 + [True] * 11 + [False] * 7
    assert not samples["target_valid"][:, 1].any()
    assert torch.allclose(samples["target_pos"][2, 0], torch.tensor([0.3, 0.0, 0.0]))
    assert labeler.pop_samples()["planner_obs"].shape == (0, 3)


def test_truncated_record_drops_the_unlabelable_tail():
    labeler = _labeler(num_slots=1, max_steps=30)
    labeler.start_episodes(torch.tensor([0]), torch.tensor([True]))
    _record_steps(labeler, 45)  # the record stops at 30 steps
    labeler.finish_episodes(torch.tensor([0]), torch.tensor([45]), torch.tensor([True]))
    samples = labeler.pop_samples()
    # 30 recorded steps minus horizon (10) and minimum segment (3) plus one
    assert samples["planner_obs"].shape[0] == 30 - 10 - 3 + 1


def test_unadmitted_episodes_are_not_labeled():
    labeler = _labeler(num_slots=1)
    labeler.start_episodes(torch.tensor([0]), torch.tensor([True]))
    _record_steps(labeler, 30)
    labeler.finish_episodes(torch.tensor([0]), torch.tensor([30]), torch.tensor([False]))
    assert labeler.pop_samples()["planner_obs"].shape[0] == 0


def test_partitioned_samples_carry_their_episode_ids():
    labeler = _labeler(num_slots=2, partition_samples=True)
    labeler.start_episodes(torch.tensor([0, 1]), torch.tensor([True, True]))
    _record_steps(labeler, 20)
    with pytest.raises(ValueError):
        labeler.finish_episodes(torch.tensor([0]), torch.tensor([20]), torch.tensor([True]))
    labeler.finish_episodes(
        torch.tensor([0, 1]),
        torch.tensor([20, 20]),
        torch.tensor([True, True]),
        partition=torch.tensor([7, 3]),
        group=torch.tensor([1, 0]),
    )
    samples = labeler.pop_samples()
    first = samples["planner_obs"][:, 0] < 100.0  # env 0's observations are 0..19, env 1's 100..119
    assert samples["partition"][first].tolist() == [7] * 20 and samples["partition"][~first].tolist() == [3] * 20
    assert samples["group"][first].tolist() == [1] * 20 and samples["group"][~first].tolist() == [0] * 20
    assert labeler.pop_samples()["partition"].shape == (0,)


def test_slot_is_reused_after_an_episode():
    labeler = _labeler(num_slots=1)
    labeler.start_episodes(torch.tensor([0]), torch.tensor([True]))
    _record_steps(labeler, 5)
    labeler.finish_episodes(torch.tensor([0]), torch.tensor([5]), torch.tensor([False]))
    labeler.start_episodes(torch.tensor([1]), torch.tensor([True]))
    assert labeler.slot_env.tolist() == [1] and int(labeler.slot_length[0]) == 0


def test_b6_fair_random_slot_assignment():
    """B6: when more envs are eligible than free slots, slots go to a random subset (not always low env ids)."""
    torch.manual_seed(0)
    num_envs = 200
    num_slots = 40
    labeler = _labeler(num_envs=num_envs, num_slots=num_slots)
    labeler.start_episodes(torch.arange(num_envs), torch.ones(num_envs, dtype=torch.bool))
    assert labeler.num_recording == num_slots
    assert labeler.stats["unrecorded_episodes"] == num_envs - num_slots
    chosen = labeler.slot_env
    # Must include envs from both halves [0, 100) and [100, 200) (deterministic slice [:40] would have 0 in upper half)
    upper_half = int((chosen >= num_envs // 2).sum())
    assert 5 <= upper_half <= num_slots - 5


def test_emit_quality_and_monotonic_episode_ids():
    """``emit_quality=True`` emits ``quality`` and strictly unique, monotonically increasing ``episode_id``s."""
    labeler = _labeler(num_envs=2, num_slots=2, emit_quality=True)
    assert set(labeler.sample_keys) == set(SAMPLE_KEYS + QUALITY_KEYS)
    empty = labeler.pop_samples()
    assert set(empty.keys()) == set(SAMPLE_KEYS + QUALITY_KEYS)
    assert empty["quality"].shape == (0,) and empty["episode_id"].shape == (0,)

    # First batch: 2 episodes with different work and denom
    labeler.start_episodes(torch.tensor([0, 1]), torch.tensor([True, True]))
    _record_steps(labeler, 10, num_envs=2, positive_work=torch.tensor([1.0, 3.0]))
    labeler.finish_episodes(
        torch.tensor([0, 1]),
        torch.tensor([10, 10]),
        torch.tensor([True, True]),
        quality_denom=torch.tensor([0.2, 2.0]),  # env 0 clamped to 0.5
    )
    s1 = labeler.pop_samples()
    assert s1["episode_id"].dtype == torch.long
    assert s1["episode_id"][:10].tolist() == [0] * 10
    assert s1["episode_id"][10:].tolist() == [1] * 10
    # env 0: -(10 * 1.0) / max(0.2, 0.5) = -20.0; env 1: -(10 * 3.0) / 2.0 = -15.0
    torch.testing.assert_close(s1["quality"][:10], torch.full((10,), -20.0))
    torch.testing.assert_close(s1["quality"][10:], torch.full((10,), -15.0))

    # Second batch: episode_id continues monotonically at 2
    labeler.start_episodes(torch.tensor([0]), torch.tensor([True]))
    _record_steps(labeler, 5, num_envs=2, positive_work=torch.tensor([2.0, 0.0]))
    labeler.finish_episodes(torch.tensor([0]), torch.tensor([5]), torch.tensor([True]))
    s2 = labeler.pop_samples()
    assert s2["episode_id"].tolist() == [2] * 5
    torch.testing.assert_close(s2["quality"], torch.full((5,), -10.0))


def test_b4_official_goal_admission_without_not_terminated(monkeypatch):
    """B4: Official ACP admits reached goal episodes even if a failure termination ended them later;
    setting ``goal_admission_requires_no_termination=True`` restores the stricter check."""
    cfg_default = HindsightContactLabelerCfg(body_names=["a"])
    assert cfg_default.goal_admission_requires_no_termination is False

    # Stub InstinctRlEnv + isaaclab.envs.common so labeling_env can be imported without launching Isaac Sim
    fake_rl_env = types.ModuleType("instinctlab.envs.manager_based_rl_env")
    fake_rl_env.InstinctRlEnv = object
    fake_common = types.ModuleType("isaaclab.envs.common")
    fake_common.VecEnvStepReturn = tuple
    monkeypatch.setitem(sys.modules, "instinctlab.envs.manager_based_rl_env", fake_rl_env)
    monkeypatch.setitem(sys.modules, "isaaclab.envs.common", fake_common)
    sys.modules.pop("instinctlab.tasks.shadowing.acp.labeling_env", None)
    labeling_env = importlib.import_module("instinctlab.tasks.shadowing.acp.labeling_env")

    def _run_finish(require_no_term: bool) -> list[bool]:
        captured: dict[str, torch.Tensor] = {}
        goal_cmd = SimpleNamespace(
            reached=torch.tensor([False, True, True]),
            replay_partition=torch.tensor([0, 1, 2]),
            replay_group=torch.tensor([0, 0, 1]),
            cut_step=torch.tensor([-1, 5, 7]),
            initial_dist_xy=torch.tensor([1.0, 3.0, 4.0]),
        )
        fake_labeler = SimpleNamespace(
            finish_episodes=lambda ids, ep_len, admitted, **kw: captured.update(admitted=admitted, **kw)
        )
        env = labeling_env.HindsightLabelingEnv.__new__(labeling_env.HindsightLabelingEnv)
        env.num_envs = 3
        env.device = torch.device("cpu")
        env.cfg = SimpleNamespace(
            goal_env_fraction=2 / 3,  # env 0 = ref, envs 1 & 2 = goal
            contact_labeler=HindsightContactLabelerCfg(
                body_names=["a"],
                partition_samples=False,
                dual_buffer=True,
                goal_admission_requires_no_termination=require_no_term,
            ),
        )
        env._goal_command = goal_cmd
        env.contact_labeler = fake_labeler
        env.finished_reference_phase = torch.zeros(3)
        env.episode_length_buf = torch.tensor([10, 10, 10])
        # env 1 reached & NOT terminated; env 2 reached & terminated later
        env.termination_manager = SimpleNamespace(terminated=torch.tensor([False, False, True]))
        env.reference_phase = lambda ids: torch.tensor([0.95, 0.0, 0.0])[ids]
        env._finish_labeled_episodes(torch.tensor([0, 1, 2]))
        return captured["admitted"].tolist()

    # Official ACP default (False): both reached goal envs (1 and 2) are admitted
    assert _run_finish(False) == [True, True, True]
    # Opt-in stricter check (True): terminated goal env 2 is rejected
    assert _run_finish(True) == [True, True, False]


def test_linear_ramp():
    assert [linear_ramp(u, 10, 20) for u in (0, 10, 20, 30, 40)] == [0.0, 0.0, 0.5, 1.0, 1.0]
    assert [linear_ramp(u, 10, 20, eta_max=0.5) for u in (0, 20, 30, 40)] == [0.0, 0.25, 0.5, 0.5]
    with pytest.raises(ValueError):
        linear_ramp(0, 0, 10, eta_max=1.5)
    with pytest.raises(ValueError):
        linear_ramp(0, 0, 0)


def test_planner_gate_per_episode_and_resume_redraw():
    """per_episode=True holds each env's gate across steps until reset, and redraws on 0 -> >0 resume jump."""
    from instinctlab.tasks.shadowing.acp.planner_handoff import planner_gate

    torch.manual_seed(42)
    num_envs = 200
    env = SimpleNamespace(
        num_envs=num_envs,
        device=torch.device("cpu"),
        training_iteration=0,
        episode_length_buf=torch.zeros(num_envs, dtype=torch.long),
    )

    # Initial get_observations() before set_training_iteration on resume: iter=0 -> eta=0 -> all zeros
    g0 = planner_gate(env, start_iteration=200, ramp_iterations=1000, eta_max=1.0, per_episode=True)
    assert g0.shape == (num_envs, 1)
    assert float(g0.sum()) == 0.0

    # Resume sets training_iteration=1200 (eta=1.0) while episode_length_buf is already > 0 (step 1)
    env.training_iteration = 1200
    env.episode_length_buf = torch.ones(num_envs, dtype=torch.long)
    g_resumed = planner_gate(env, start_iteration=200, ramp_iterations=1000, eta_max=1.0, per_episode=True)
    assert float(g_resumed.mean()) == 1.0, "resume transition 0 -> >0 must redraw instead of locking gate=0"

    # Mid-episode stability at intermediate eta=0.5: only reset envs (episode_length_buf == 0) redraw
    env2 = SimpleNamespace(
        num_envs=num_envs,
        device=torch.device("cpu"),
        training_iteration=700,
        episode_length_buf=torch.zeros(num_envs, dtype=torch.long),
    )
    g_start = planner_gate(env2, start_iteration=200, ramp_iterations=1000, eta_max=1.0, per_episode=True)
    assert 0.35 < float(g_start.mean()) < 0.65
    env2.episode_length_buf = torch.full((num_envs,), 5, dtype=torch.long)
    g_mid = planner_gate(env2, start_iteration=200, ramp_iterations=1000, eta_max=1.0, per_episode=True)
    assert torch.equal(g_mid, g_start)

    # Advance iteration past ramp (eta=1.0) while only first 50 envs reset -> first 50 become 1.0, rest stay fixed
    env2.training_iteration = 1500
    env2.episode_length_buf[:50] = 0
    g_partial = planner_gate(env2, start_iteration=200, ramp_iterations=1000, eta_max=1.0, per_episode=True)
    assert float(g_partial[:50].mean()) == 1.0
    assert torch.equal(g_partial[50:], g_start[50:])


def test_pos_far_from_ref_vel_scale(monkeypatch):
    import instinctlab.motion_reference.utils as mr_utils
    from instinctlab.envs.mdp.terminations.motion_reference import pos_far_from_ref

    class _FakeRef:
        ALL_INDICES = torch.arange(2)
        aiming_frame_idx = torch.zeros(2, dtype=torch.long)

        class data:
            # env 0 stationary, env 1 moving at 2.0 m/s
            base_lin_vel_w = torch.tensor([[[0.0, 0.0, 0.0]], [[2.0, 0.0, 0.0]]])

    class _FakeEnv:
        scene = {"motion_reference": _FakeRef()}

    monkeypatch.setattr(
        mr_utils, "get_base_position_distance", lambda *a, **k: torch.tensor([[0.0, 0.0, 0.6], [0.0, 0.0, 0.6]])
    )
    monkeypatch.setattr(mr_utils, "matching_reference_timing", lambda env, d, ref, **k: d)

    # Without vel_scale: both envs exceed 0.25 m
    assert pos_far_from_ref(_FakeEnv(), distance_threshold=0.25, height_only=True, vel_scale=0.0).tolist() == [
        True,
        True,
    ]
    # With vel_scale=0.5: env 0 threshold stays 0.25 m (True), env 1 relaxes to 0.25 + 0.5*2.0 = 1.25 m (False)
    assert pos_far_from_ref(_FakeEnv(), distance_threshold=0.25, height_only=True, vel_scale=0.5).tolist() == [
        True,
        False,
    ]
