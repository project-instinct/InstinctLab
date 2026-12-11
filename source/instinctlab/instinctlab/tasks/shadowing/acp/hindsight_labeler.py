"""Hindsight contact labeling of the policy's own rollouts (ACP stage 2, paper "Hindsight Contact Labeling").

The labeler records the trajectories of selected episodes (planner observation, per-body contact state, body
positions, base pose; at most ``max_recorded_steps`` steps) in a fixed pool of recording slots. When an episode ends
and is admitted, it is scanned backward: for every recorded step and contact body, the next contact onset at or after
that step (contact gaps shorter than ``min_gap_steps`` filled, then segments shorter than ``min_contact_steps``
removed) within the horizon gives the target, expressed in that step's body-yaw frame and kept if it lies inside the
scan footprint. Each recorded step becomes one sample ``(planner_obs, target_pos, target_valid)`` for the planner's
replay.

Which episodes are recorded and admitted is the environment's decision (``labeling_env.HindsightLabelingEnv``): it
passes an ``eligible`` mask when episodes start and an ``admitted`` mask when they end. A recording slot is taken at
the episode start, so memory is bounded by ``num_slots`` and not by the number of environments; when more episodes
are eligible than slots are free, the slots go to a random subset of them.

Everything here is plain torch on tensors the environment hands in, so it is tested without a simulator.
"""

from __future__ import annotations

import torch
from dataclasses import MISSING

from isaaclab.utils.configclass import configclass

#: Keys of one sample (cross-repo contract with Instinct-RL's ``PlannerAlgoMixin``).
SAMPLE_KEYS = ("planner_obs", "target_pos", "target_valid")
#: With ``partition_samples`` every sample also carries its replay partition and group (Instinct-RL's
#: ``PARTITIONED_SAMPLE_KEYS``).
PARTITION_KEYS = ("partition", "group")
#: With ``emit_quality`` (or ``dual_buffer``) every sample also carries its episode's quality (float32, higher is
#: better) and a unique, monotonically increasing episode id (int64), for episodic-quality replay eviction.
QUALITY_KEYS = ("quality", "episode_id")
#: With ``dual_buffer`` (ACP stage 3) every sample also carries ``buffer_id`` (0 = reference, 1 = goal).
BUFFER_KEYS = ("buffer_id",)


def label_next_contacts(
    contact: torch.Tensor,
    body_pos_w: torch.Tensor,
    root_pos_w: torch.Tensor,
    root_yaw: torch.Tensor,
    length: torch.Tensor,
    horizon_steps: int,
    min_contact_steps: int,
    footprint: tuple[tuple[float, float], tuple[float, float]],
    min_gap_steps: int = 0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Next-contact targets of recorded trajectories.

    Args:
        contact: (S, L, B) contact state of each body at each recorded step.
        body_pos_w: (S, L, B, 3) body positions in the world frame.
        root_pos_w: (S, L, 3) base positions in the world frame.
        root_yaw: (S, L) base yaw.
        length: (S,) number of valid steps of each trajectory; later steps are ignored.
        horizon_steps: An onset at most this many steps ahead is a target.
        min_contact_steps: Contact segments shorter than this are removed before the onset search.
        footprint: ``((x_min, x_max), (y_min, y_max))`` of kept targets in the body-yaw frame.
        min_gap_steps: Interior non-contact gaps shorter than this are filled before segment filtering.

    Returns:
        Targets (S, L, B, 3) in each step's body-yaw frame, zero where not valid, and their validity (S, L, B).
    """
    num_slots, num_steps, num_bodies = contact.shape
    device = contact.device
    steps = torch.arange(num_steps, device=device)
    in_range = steps.unsqueeze(0) < length.unsqueeze(1)  # (S, L)
    flags = (contact & in_range.unsqueeze(-1)).transpose(1, 2).reshape(-1, num_steps)  # (S * B, L)
    row_offset = torch.arange(flags.shape[0], device=device).unsqueeze(1) * (num_steps + 1)
    if min_gap_steps > 0:
        # fill interior non-contact gaps shorter than min_gap_steps before checking segment lengths
        gap = ~flags
        gap_previous = torch.cat([torch.zeros_like(gap[:, :1]), gap[:, :-1]], dim=1)
        gap_id = (torch.cumsum(gap & ~gap_previous, dim=1) + row_offset).flatten()
        gap_length = torch.zeros(flags.shape[0] * (num_steps + 1), dtype=torch.long, device=device)
        gap_length.index_add_(0, gap_id, gap.flatten().long())
        short_gap = gap & (gap_length[gap_id].reshape(gap.shape) < min_gap_steps)
        seen_contact = torch.cumsum(flags.long(), dim=1) > 0
        future_contact = torch.flip(torch.cumsum(torch.flip(flags.long(), dims=[1]), dim=1), dims=[1]) > 0
        flags = flags | (short_gap & seen_contact & future_contact)
    previous = torch.cat([torch.zeros_like(flags[:, :1]), flags[:, :-1]], dim=1)
    # drop short contact segments: number every segment of a row, count its steps, keep the long ones
    segment_id = torch.cumsum(flags & ~previous, dim=1)  # 1-based within the row, valid where flags
    global_id = (segment_id + row_offset).flatten()
    segment_length = torch.zeros(flags.shape[0] * (num_steps + 1), dtype=torch.long, device=device)
    segment_length.index_add_(0, global_id, flags.flatten().long())
    kept = flags & (segment_length[global_id].reshape(flags.shape) >= min_contact_steps)
    # next onset at or after each step: reverse cumulative minimum over the onset steps
    kept_previous = torch.cat([torch.zeros_like(kept[:, :1]), kept[:, :-1]], dim=1)
    onset_step = torch.where(
        kept & ~kept_previous, steps.unsqueeze(0), torch.full_like(kept, num_steps, dtype=torch.long)
    )
    next_onset = torch.flip(torch.cummin(torch.flip(onset_step, dims=[1]), dim=1).values, dims=[1])
    next_onset = next_onset.reshape(num_slots, num_bodies, num_steps).transpose(1, 2)  # (S, L, B)
    valid = (next_onset < num_steps) & (next_onset - steps.view(1, -1, 1) <= horizon_steps) & in_range.unsqueeze(-1)
    # onset positions in the body-yaw frame of each step
    onset_index = next_onset.clamp(max=num_steps - 1)
    slot_index = torch.arange(num_slots, device=device).view(-1, 1, 1)
    body_index = torch.arange(num_bodies, device=device).view(1, 1, -1)
    offset = body_pos_w[slot_index, onset_index, body_index] - root_pos_w.unsqueeze(2)  # (S, L, B, 3)
    cos, sin = torch.cos(root_yaw).unsqueeze(-1), torch.sin(root_yaw).unsqueeze(-1)
    local = torch.stack(
        [cos * offset[..., 0] + sin * offset[..., 1], -sin * offset[..., 0] + cos * offset[..., 1], offset[..., 2]],
        dim=-1,
    )
    (x_min, x_max), (y_min, y_max) = footprint
    inside = (local[..., 0] >= x_min) & (local[..., 0] <= x_max) & (local[..., 1] >= y_min) & (local[..., 1] <= y_max)
    valid = valid & inside
    return local * valid.unsqueeze(-1), valid


@configclass
class HindsightContactLabelerCfg:
    """Settings of :class:`HindsightContactLabeler` (defaults: ACP Supp. Table S5) and of the admission rule the
    environment applies (``start_phase_max``, ``end_phase_min``, ``goal_admission_requires_no_termination``)."""

    obs_group: str = "planner"
    """Observation group recorded as the planner input."""

    body_names: list[str] = MISSING
    """Contact bodies, in the planner's output order."""

    asset_name: str = "robot"
    sensor_name: str = "contact_forces"
    """Contact sensor filtered to the terrain collider (``filter_prim_paths_expr``), so self-contacts do not count."""
    motion_reference_name: str = "motion_reference"

    force_threshold: float = 1.0
    """A body is in contact when its terrain contact force exceeds this (N)."""

    use_vertical_force: bool = False
    """Compare the vertical component ``|F_z|`` of the terrain contact force with ``force_threshold`` instead of the
    force norm (the official ACP release uses ``F_z > 1 N``)."""

    contact_point: bool = False
    """Label the terrain contact point the contact sensor reports (it must track contact points) instead of the body
    origin, so the labels mark the same point as the dataset's contact targets (the annotated terrain point)."""

    min_gap_steps: int = 5
    """Interior non-contact gaps shorter than this many control steps are filled before segment filtering."""

    min_contact_steps: int = 10
    """Contact segments shorter than this many control steps are discarded."""

    horizon_s: float = 1.5
    """Contact lookahead horizon. An episode longer than its record loses the steps whose lookahead reaches past the
    record's end."""

    footprint: tuple[tuple[float, float], tuple[float, float]] = ((-0.8, 0.8), (-0.5, 0.5))
    """Kept targets lie in this ``((x_min, x_max), (y_min, y_max))`` box of the body-yaw frame (the planner scan)."""

    max_recorded_steps: int = 1000
    """Steps recorded per episode; later steps are not recorded (separate from the episode timeout)."""

    num_slots: int = 512
    """Episodes recorded at once (memory: ``num_slots * max_recorded_steps`` steps)."""

    start_phase_max: float = 0.1
    """Reference-env eligibility: the episode starts at most at this fraction of its reference clip."""

    end_phase_min: float = 0.9
    """Reference-env admission: the episode reaches at least this fraction of its reference clip."""

    goal_admission_requires_no_termination: bool = False
    """Goal-env admission: False (official ACP) admits every episode that came within the command's success radius
    and height tolerance of its goal (0.5 m, 0.1 m), whatever ended it later; True also requires that no failure
    termination ended it."""

    partition_samples: bool = False
    """The samples carry ``partition`` and ``group`` ids (per episode: reference clip and terrain category, or goal
    tile and terrain type) for a partitioned, group-balanced planner replay."""

    emit_quality: bool = False
    """The samples carry ``quality`` (``-positive_work / max(d_init, 0.5)`` of their episode, ``d_init`` = 1 for
    reference episodes) and ``episode_id``. Always on with ``dual_buffer``."""

    dual_buffer: bool = False
    """ACP stage 3: the samples carry ``buffer_id`` (0 = reference, 1 = goal) for the dual-buffer replay routing."""

    infos_key: str = "planner_samples"
    """Key of the samples in the step ``extras``."""


class HindsightContactLabeler:
    """Records eligible episodes in recording slots and turns admitted ones into planner samples.

    Call order per environment step: :meth:`finish_episodes` for the envs about to be reset (their episode data is
    still intact), :meth:`start_episodes` once they are reset, and :meth:`record` after the observations of the
    step are computed; :meth:`pop_samples` returns what the finished episodes produced.
    """

    def __init__(self, cfg: HindsightContactLabelerCfg, num_envs: int, obs_size: int, step_dt: float, device):
        self.cfg = cfg
        self.num_bodies = len(cfg.body_names)
        self.horizon_steps = int(round(cfg.horizon_s / step_dt))
        self.device = torch.device(device)
        self.emit_quality = cfg.emit_quality or cfg.dual_buffer
        num_slots, num_steps = cfg.num_slots, cfg.max_recorded_steps
        self.obs = torch.zeros(num_slots, num_steps, obs_size, device=self.device)
        self.contact = torch.zeros(num_slots, num_steps, self.num_bodies, dtype=torch.bool, device=self.device)
        self.body_pos_w = torch.zeros(num_slots, num_steps, self.num_bodies, 3, device=self.device)
        self.root_pos_w = torch.zeros(num_slots, num_steps, 3, device=self.device)
        self.root_yaw = torch.zeros(num_slots, num_steps, device=self.device)
        self.work = torch.zeros(num_slots, num_steps, device=self.device) if self.emit_quality else None
        self.slot_length = torch.zeros(num_slots, dtype=torch.long, device=self.device)
        self.slot_env = torch.full((num_slots,), -1, dtype=torch.long, device=self.device)
        self.env_slot = torch.full((num_envs,), -1, dtype=torch.long, device=self.device)
        self.next_episode_id = 0
        self._samples: list[dict[str, torch.Tensor]] = []
        self.stats = {"admitted_episodes": 0, "rejected_episodes": 0, "unrecorded_episodes": 0}
        self.sample_keys = (
            SAMPLE_KEYS
            + (PARTITION_KEYS if cfg.partition_samples else ())
            + (QUALITY_KEYS if self.emit_quality else ())
            + (BUFFER_KEYS if cfg.dual_buffer else ())
        )
        long = torch.zeros(0, dtype=torch.long, device=self.device)
        self._empty = {
            "planner_obs": torch.zeros(0, obs_size, device=self.device),
            "target_pos": torch.zeros(0, self.num_bodies, 3, device=self.device),
            "target_valid": torch.zeros(0, self.num_bodies, dtype=torch.bool, device=self.device),
            "partition": long,
            "group": long,
            "quality": torch.zeros(0, dtype=torch.float32, device=self.device),
            "episode_id": long,
            "buffer_id": long,
        }

    def start_episodes(self, env_ids: torch.Tensor, eligible: torch.Tensor) -> None:
        """Give a free slot to the ``eligible`` (bool, per ``env_ids``) envs; a random subset of them when there are
        fewer free slots than eligible envs, so no env id range is favored."""
        eligible_envs = env_ids[eligible.bool()]
        free = (self.slot_env < 0).nonzero().squeeze(-1)
        num = min(len(eligible_envs), len(free))
        self.stats["unrecorded_episodes"] += len(eligible_envs) - num
        if num < len(eligible_envs):
            eligible_envs = eligible_envs[torch.randperm(len(eligible_envs), device=eligible_envs.device)]
        slots, envs = free[:num], eligible_envs[:num]
        self.slot_env[slots] = envs
        self.env_slot[envs] = slots
        self.slot_length[slots] = 0
        if self.work is not None:
            self.work[slots] = 0.0

    def record(
        self,
        planner_obs: torch.Tensor,
        contact: torch.Tensor,
        body_pos_w: torch.Tensor,
        root_pos_w: torch.Tensor,
        root_yaw: torch.Tensor,
        positive_work: torch.Tensor | None = None,
    ) -> None:
        """Append the current step of every recorded env (all inputs are per env: (N, ...); ``contact`` (N, B) bool;
        ``positive_work`` (N,), needed with quality)."""
        slots = ((self.slot_env >= 0) & (self.slot_length < self.cfg.max_recorded_steps)).nonzero().squeeze(-1)
        envs, steps = self.slot_env[slots], self.slot_length[slots]
        self.obs[slots, steps] = planner_obs[envs]
        self.contact[slots, steps] = contact[envs]
        self.body_pos_w[slots, steps] = body_pos_w[envs]
        self.root_pos_w[slots, steps] = root_pos_w[envs]
        self.root_yaw[slots, steps] = root_yaw[envs]
        if self.work is not None:
            if positive_work is None:
                raise ValueError("emit_quality needs the positive work of every step")
            self.work[slots, steps] = positive_work[envs]
        self.slot_length[slots] += 1

    def finish_episodes(
        self,
        env_ids: torch.Tensor,
        episode_length: torch.Tensor,
        admitted: torch.Tensor,
        partition: torch.Tensor | None = None,
        group: torch.Tensor | None = None,
        cut_length: torch.Tensor | None = None,
        quality_denom: torch.Tensor | None = None,
        buffer_id: torch.Tensor | None = None,
    ) -> None:
        """Label the ``admitted`` episodes of ``env_ids`` and free their slots. All arguments are per ``env_ids``.

        Args:
            episode_length: Steps of each episode (beyond the record when the episode was longer than it).
            admitted: Bool, the episodes to label.
            partition, group: Replay partition and group of each episode (with ``partition_samples``).
            cut_length: Last step index to emit (inclusive), -1 for no cut (goal episodes stop at the goal).
            quality_denom: ``d_init`` of each episode's quality (default 1).
            buffer_id: 0 = reference, 1 = goal (with ``dual_buffer``).
        """
        if self.cfg.partition_samples and (partition is None or group is None):
            raise ValueError("partition_samples needs the partition and group of every finished episode")
        if self.cfg.dual_buffer and buffer_id is None:
            raise ValueError("dual_buffer needs the buffer_id of every finished episode")
        slots = self.env_slot[env_ids]
        recorded = slots >= 0
        chosen = recorded & admitted.to(self.device).bool()
        self.stats["admitted_episodes"] += int(chosen.sum())
        self.stats["rejected_episodes"] += int((recorded & ~chosen).sum())
        if bool(chosen.any()):

            def pick(values: torch.Tensor | None) -> torch.Tensor | None:
                return None if values is None else values.to(self.device)[chosen]

            self._samples.append(
                self._label(
                    slots[chosen],
                    pick(episode_length),
                    partition=pick(partition),
                    group=pick(group),
                    cut_length=pick(cut_length),
                    quality_denom=pick(quality_denom),
                    buffer_id=pick(buffer_id),
                )
            )
        self.slot_env[slots[recorded]] = -1
        self.env_slot[env_ids[recorded]] = -1

    def _label(
        self,
        slots: torch.Tensor,
        episode_length: torch.Tensor,
        partition: torch.Tensor | None,
        group: torch.Tensor | None,
        cut_length: torch.Tensor | None,
        quality_denom: torch.Tensor | None,
        buffer_id: torch.Tensor | None,
    ) -> dict[str, torch.Tensor]:
        """Samples of the recorded ``slots`` (one episode each)."""
        length = self.slot_length[slots]
        target_pos, target_valid = label_next_contacts(
            self.contact[slots],
            self.body_pos_w[slots],
            self.root_pos_w[slots],
            self.root_yaw[slots],
            length,
            self.horizon_steps,
            self.cfg.min_contact_steps,
            self.cfg.footprint,
            min_gap_steps=self.cfg.min_gap_steps,
        )
        # an episode longer than its record hides the onsets after the record's end: drop the steps whose
        # horizon (plus the segment-length check) reaches past it
        truncated = episode_length > length
        usable = torch.where(truncated, length - self.horizon_steps - self.cfg.min_contact_steps + 1, length)
        if cut_length is not None:
            usable = torch.where(cut_length >= 0, torch.minimum(usable, cut_length + 1), usable)
        usable = usable.clamp_min(0)
        rows = torch.arange(self.cfg.max_recorded_steps, device=self.device).unsqueeze(0) < usable.unsqueeze(1)

        def per_step(values: torch.Tensor) -> torch.Tensor:
            return values.unsqueeze(1).expand(-1, rows.shape[1])[rows]

        samples = {
            "planner_obs": self.obs[slots][rows],
            "target_pos": target_pos[rows],
            "target_valid": target_valid[rows],
        }
        if self.cfg.partition_samples:
            samples["partition"], samples["group"] = per_step(partition.long()), per_step(group.long())
        if self.emit_quality:
            work = (self.work[slots] * rows).sum(dim=1)
            denom = torch.ones_like(work) if quality_denom is None else quality_denom.float().clamp_min(0.5)
            samples["quality"] = per_step((-work / denom).float())
            episode_ids = self.next_episode_id + torch.arange(len(slots), dtype=torch.long, device=self.device)
            self.next_episode_id += len(slots)
            samples["episode_id"] = per_step(episode_ids)
        if self.cfg.dual_buffer:
            samples["buffer_id"] = per_step(buffer_id.long())
        return samples

    def pop_samples(self) -> dict[str, torch.Tensor]:
        """Samples of the episodes finished since the last call (K may be 0)."""
        samples = self._samples or [self._empty]
        self._samples = []
        return {k: torch.cat([s[k] for s in samples]) for k in self.sample_keys}

    @property
    def num_recording(self) -> int:
        return int((self.slot_env >= 0).sum())
