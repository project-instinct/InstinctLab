"""CPU unit tests for ``scripts/acp/annotate_motion_contacts.py``."""

from __future__ import annotations

import importlib.util
import os
from types import SimpleNamespace

import numpy as np
import torch
import trimesh


def _load_annotate_module():
    repo_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.realpath(__file__)))))
    script_path = os.path.join(repo_root, "scripts", "acp", "annotate_motion_contacts.py")
    spec = importlib.util.spec_from_file_location("annotate_motion_contacts", script_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class _IdentityChain:
    """Minimal FK stub placing every requested link at identity in the base frame."""

    def get_joint_parameter_names(self):
        return ["j0"]

    def get_frame_indices(self, *links):
        return list(links)

    def forward_kinematics(self, joint_pos, links):
        num_frames = joint_pos.shape[0]
        eye = torch.eye(4, dtype=torch.float64).unsqueeze(0).expand(num_frames, -1, -1)
        return {link: SimpleNamespace(get_matrix=lambda e=eye: e) for link in links}


def test_annotate_convex_edge_hover_no_false_positive():
    """A limb hovering horizontally past a box edge has dot(p - closest, n) == 0 but euclid_dist > distance,
    so it must NOT be falsely marked in contact."""
    mod = _load_annotate_module()

    # Closed 2 x 2 x 1 m box: x in [0, 2], y in [-1, 1], z in [0, 1]
    box = trimesh.creation.box(extents=[2.0, 2.0, 1.0], transform=trimesh.transformations.translation_matrix([1.0, 0.0, 0.5]))

    num_frames = 20
    motion = {
        "framerate": np.array(50.0),
        "joint_names": np.array(["j0"]),
        "joint_pos": np.zeros((num_frames, 1), dtype=np.float64),
        "base_pos_w": np.zeros((num_frames, 3), dtype=np.float64),
        "base_quat_w": np.tile(np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64), (num_frames, 1)),
    }
    body_points = {
        # Hovering 0.25 m past the +x convex edge at exact top height z=1.0 (dot with top normal = 0!)
        "hover_edge": [("hover_edge", np.array([[2.25, 0.0, 1.0]], dtype=np.float64))],
        # Hovering 0.20 m past +x edge and 0.10 m above top edge (diagonal outside convex edge)
        "hover_diag": [("hover_diag", np.array([[2.20, 0.0, 1.10]], dtype=np.float64))],
        # True contact 0.01 m above box top face
        "true_top": [("true_top", np.array([[1.0, 0.0, 1.01]], dtype=np.float64))],
        # Mild penetration 0.05 m below box top face (< max_penetration=0.3)
        "mild_pen": [("mild_pen", np.array([[1.0, 0.0, 0.95]], dtype=np.float64))],
        # Deep penetration 0.40 m inside box (> max_penetration=0.3)
        "deep_pen": [("deep_pen", np.array([[1.0, 0.0, 0.60]], dtype=np.float64))],
    }
    params = {"distance": 0.04, "max_penetration": 0.3, "speed": 1.0, "min_gap": 0.06, "min_contact": 0.06}

    flag, pos = mod.annotate(motion, box, _IdentityChain(), body_points, params)
    assert flag.shape == (num_frames, 5)
    assert not flag[:, 0].any(), "hovering past convex edge must not trigger false contact"
    assert not flag[:, 1].any(), "hovering diagonally past convex edge must not trigger false contact"
    assert flag[:, 2].all(), "point 1 cm above top face must be marked in contact"
    assert flag[:, 3].all(), "mild penetration (5 cm) must be marked in contact"
    assert not flag[:, 4].any(), "deep penetration (40 cm > 30 cm) must be ignored"
    np.testing.assert_allclose(pos[0, 2], [1.0, 0.0, 1.0], atol=1e-5)
    np.testing.assert_allclose(pos[0, 3], [1.0, 0.0, 1.0], atol=1e-5)
