"""IMU->joint transfer-loss table, and the Matchmaker assignment built on it.

Mirrors ``IMUCoCo.__update_min_loss_device_mapping``: for each joint node, pick
the device whose transfer loss is lowest. The official code resolves a device's
mesh vertex from its 3D coordinates; we index the table with the exact vertex ids
the dataset uses, which is the same lookup without the nearest-vertex step.
"""

import numpy as np
import torch

from . import vids


def load(path) -> np.ndarray:
    """Load the official ``all_error_loss_map.pth`` as a (24, 6890) float array."""
    t = torch.load(path, map_location='cpu', weights_only=True)
    a = t.numpy() if isinstance(t, torch.Tensor) else np.asarray(t)
    if a.shape != (vids.NUM_JOINTS, vids.SMPL_NUM_VERTICES):
        raise ValueError(f"expected loss map of shape (24, 6890), got {a.shape}")
    if not np.isfinite(a).all():
        raise ValueError("loss map contains non-finite values")
    return a.astype(np.float32)


def assign(mesh_transfer_loss: np.ndarray, vertex_ids):
    """Device index serving each joint. Equivalent to Matchmaker's argmin."""
    return np.argmin(mesh_transfer_loss[:, list(vertex_ids)], axis=1)


def joint_losses(mesh_transfer_loss: np.ndarray, vertex_ids) -> np.ndarray:
    """Per-joint transfer loss for a given device set, shape (24,)."""
    return mesh_transfer_loss[:, list(vertex_ids)].min(axis=1)


def score(mesh_transfer_loss: np.ndarray, vertex_ids, joints=None) -> float:
    """Mean per-joint loss over ``joints``; lower is better."""
    joints = vids.EVAL_JOINTS if joints is None else joints
    return float(joint_losses(mesh_transfer_loss, vertex_ids)[list(joints)].mean())


def blind_spot(mesh_transfer_loss: np.ndarray, vertex_ids, joints=None):
    """Joints the device set serves worst -- what the downstream model must invent.

    Ranked by loss; a placement with a small mean but a couple of bad joints will
    still hallucinate on those limbs, so the worst joints matter as much as the mean.
    """
    joints = vids.EVAL_JOINTS if joints is None else joints
    losses = joint_losses(mesh_transfer_loss, vertex_ids)
    order = sorted(joints, key=lambda j: -losses[j])
    return [(j, float(losses[j])) for j in order]
