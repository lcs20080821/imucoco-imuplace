"""Which device serves which joint, and which body parts are left uninstrumented.

Pure functions over the loss map; no SMPL model, no GPU.
"""

import numpy as np

from . import vids


def subset_names(dominant='right', regions=('upper', 'lower', 'torso'), k=(1, 2, 3)):
    """Candidate device-name tuples to rank.

    Every k-subset of the regional candidates, plus the standard three as one
    explicit reference set. Duplicates are dropped because the standard three are
    also a k-subset of the pool.
    """
    from itertools import combinations

    pool = vids.STANDARD + [f'a{i}_{r}' for r in regions for i in range(1, 6)]
    out = [tuple(vids.STANDARD)]
    for size in k:
        out.extend(combinations(pool, size))
    return list(dict.fromkeys(out))


def rank(mesh_transfer_loss, dominant='right', regions=('upper', 'lower', 'torso'),
         k=(1, 2, 3), joints=None):
    """Rank candidate device sets by mean transfer loss over the evaluated joints.

    Returns a list of dicts sorted best-first.
    """
    table = vids.candidates(dominant)
    joints = vids.EVAL_JOINTS if joints is None else joints
    rows = []
    for names in subset_names(dominant, regions, k):
        vids_ = [table[n] for n in names]
        losses = mesh_transfer_loss[:, vids_].min(axis=1)
        worst_joint = max(joints, key=lambda j: losses[j])
        rows.append({
            'devices': '+'.join(names),
            'n_devices': len(names),
            'mean_loss': float(losses[joints].mean()),
            'max_joint_loss': float(losses[worst_joint]),
            'worst_joint': worst_joint,
        })
    # Rank within a fixed device count: more devices can only lower the min-loss,
    # so mixing sizes would make n=3 win every comparison by construction.
    rows.sort(key=lambda r: (r['n_devices'], r['mean_loss']))
    return rows


def enumerate_subsets(mesh_transfer_loss, dominant='right', k=1):
    """Every size-``k`` subset of the 18 candidates, with per-joint losses.

    Returns ``(names, combos, losses)``: ``names`` is the candidate pool,
    ``combos`` an ``(n_subsets, k)`` array of pool indices, ``losses`` the
    ``(n_subsets, 24)`` per-joint min transfer loss (vectorized, C(18,6)=18564
    so exact search is cheap).
    """
    from itertools import combinations

    table = vids.candidates(dominant)
    names = list(table)
    if not 1 <= k <= len(names):
        raise ValueError(f"k must be in 1..{len(names)}, got {k}")
    vid = np.array([table[n] for n in names], dtype=np.int64)
    combos = np.array(list(combinations(range(len(names)), k)), dtype=np.int64)
    losses = mesh_transfer_loss[:, vid[combos]].min(axis=2).T
    return names, combos, losses


def rank_weighted(mesh_transfer_loss, joint_weights, dominant='right',
                  k=(1, 2, 3), top=None):
    """Rank exact k-subsets by a 24-vector of joint weights; lower is better.

    ``top`` keeps only the best N rows per device count. Each row also reports
    the unweighted mean over ``EVAL_JOINTS`` so weighted presets stay comparable.
    """
    w = np.asarray(joint_weights, dtype=np.float64)
    if w.shape != (vids.NUM_JOINTS,):
        raise ValueError(f"joint_weights must have shape (24,), got {w.shape}")
    if (w < 0).any() or w.sum() <= 0:
        raise ValueError("joint_weights must be non-negative with a positive sum")

    sizes = (k,) if isinstance(k, int) else tuple(k)
    rows = []
    for size in sizes:
        names, combos, losses = enumerate_subsets(mesh_transfer_loss, dominant, size)
        scores = losses @ w / w.sum()
        order = np.argsort(scores, kind='stable')
        if top is not None:
            order = order[:top]
        for rank_i, i in enumerate(order, start=1):
            worst_joint = max(vids.EVAL_JOINTS,
                              key=lambda j: losses[i, j])
            rows.append({
                'dominant': dominant,
                'k': size,
                'rank': rank_i,
                'devices': '+'.join(names[c] for c in combos[i]),
                'weighted_loss': float(scores[i]),
                'mean_loss': float(losses[i, vids.EVAL_JOINTS].mean()),
                'max_joint_loss': float(losses[i, worst_joint]),
                'worst_joint': worst_joint,
            })
    return rows


def marginal_gain(mesh_transfer_loss, dominant='right', k=(1, 2, 3, 4, 5, 6),
                  joints=None):
    """D2: optimal exact subset per device count and the gain of one more device.

    ``delta_loss`` / ``pct_reduction`` compare against the previous (k-1)
    configuration and against the single-device best; ``next_*`` fields hold the
    forward gain of adding the (k+1)-th device. ``delta_vs_standard3`` is how
    much better (positive) than the paper's wrist+pocket+ear set.
    """
    joints = vids.EVAL_JOINTS if joints is None else list(joints)
    sizes = (k,) if isinstance(k, int) else tuple(k)
    table = vids.candidates(dominant)
    std3 = float(mesh_transfer_loss[:, [table[n] for n in vids.STANDARD]]
                 .min(axis=1)[joints].mean())

    best = []
    for size in sizes:
        names, combos, losses = enumerate_subsets(mesh_transfer_loss, dominant, size)
        scores = losses[:, joints].mean(axis=1)
        i = int(np.argmin(scores))
        worst_joint = max(joints, key=lambda j: losses[i, j])
        best.append({
            'k': size,
            'devices': '+'.join(names[c] for c in combos[i]),
            'mean_loss': float(scores[i]),
            'max_joint_loss': float(losses[i, worst_joint]),
            'worst_joint': worst_joint,
        })

    first = best[0]['mean_loss']
    rows = []
    for i, row in enumerate(best):
        prev = best[i - 1]['mean_loss'] if i else None
        nxt = best[i + 1]['mean_loss'] if i + 1 < len(best) else None
        delta_prev = None if prev is None else prev - row['mean_loss']
        next_delta = None if nxt is None else row['mean_loss'] - nxt
        rows.append({
            'dominant': dominant,
            **row,
            'delta_from_prev': delta_prev,
            'pct_reduction_from_prev': None if prev is None else 100 * delta_prev / prev,
            'cumulative_delta_vs_k1': first - row['mean_loss'],
            'pct_reduction_vs_k1': 100 * (first - row['mean_loss']) / first,
            'next_delta_loss': next_delta,
            'next_pct_reduction': (None if next_delta is None
                                   else 100 * next_delta / row['mean_loss']),
            'standard3_loss': std3,
            'delta_vs_standard3': std3 - row['mean_loss'],
            'pct_delta_vs_standard3': 100 * (std3 - row['mean_loss']) / std3,
        })
    return rows


def coverage(mesh_transfer_loss, device_names, dominant='right', joints=None):
    """Per-joint table for one device set: who serves it, and how badly.

    ``unserved`` means no device in the set is the best available proxy for that
    joint -- the downstream model has to invent the motion.
    """
    table = vids.candidates(dominant)
    joints = vids.EVAL_JOINTS if joints is None else joints
    vids_ = [table[n] for n in device_names]
    sub = mesh_transfer_loss[:, vids_]
    best_local = np.argmin(sub, axis=1)
    # Full-body optimum: the best any vertex could do. The gap is what this
    # placement set gives up versus an ideal dense instrumentation.
    best_global = mesh_transfer_loss.min(axis=1)
    rows = []
    for j in range(vids.NUM_JOINTS):
        loss = float(sub[j, best_local[j]])
        rows.append({
            'joint': j,
            'evaluated': j in joints,
            'served_by': device_names[best_local[j]],
            'loss': loss,
            'loss_gap_vs_best_vertex': loss - float(best_global[j]),
        })
    return rows


def suggest_for_joints(mesh_transfer_loss, dominant='right', joints=None, top=5):
    """Cheapest placement for each joint -- the paper's per-activity advice, per joint."""
    table = vids.candidates(dominant)
    names = list(table)
    vids_ = [table[n] for n in names]
    joints = vids.EVAL_JOINTS if joints is None else joints
    out = {}
    for j in joints:
        order = np.argsort(mesh_transfer_loss[j, vids_])[:top]
        out[j] = [(names[i], float(mesh_transfer_loss[j, vids_[i]])) for i in order]
    return out
