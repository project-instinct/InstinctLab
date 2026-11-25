"""Planner-in-the-loop inference of ACP stage-2/3 checkpoints, shared by the ``scripts/acp`` entry scripts.

Training composes the tracker's observation inside ``ContactPlannerPPO.act``; inference does the same steps by hand:
normalize the policy observation, let the planner fill the contact-target slot (where the gate observation is set),
act deterministically, and send the planner's targets to the env as policy feedback (``track_planned_contact``,
``critic_goal`` and the debug markers read them) before it steps.
"""

from __future__ import annotations

import torch


def has_planner(runner) -> bool:
    """Whether the runner's algorithm carries a contact planner (``ContactPlannerPPO``)."""
    return hasattr(runner.alg, "compose_policy_obs")


def planner_actions(runner, env, obs: torch.Tensor, extras: dict) -> torch.Tensor:
    """Deterministic actions of a planner runner for ``obs`` / ``extras`` (from ``get_observations`` or ``step``);
    sets the planner's targets as the env's policy feedback for the next ``env.step``."""
    alg = runner.alg
    device = runner.device
    obs = obs.to(device)
    extra_obs = {k: v.to(device) for k, v in extras["observations"].items()}
    normalizer = runner.normalizers.get("policy")
    normalized = normalizer(obs) if normalizer is not None else obs
    composed = alg.compose_policy_obs(normalized, extra_obs, target_noise=False)
    actions = alg.actor_critic.act_inference(composed)
    env.set_policy_feedback(alg.get_policy_feedback())
    return actions


def planner_step(runner, env, obs: torch.Tensor, extras: dict):
    """One env step with :func:`planner_actions`; returns ``env.step``'s ``(obs, rewards, dones, extras)``."""
    return env.step(planner_actions(runner, env, obs, extras))
