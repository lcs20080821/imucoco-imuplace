"""P5/B: joint-weight presets for the smart-clothing pocket simulation.

Each preset re-weights the 24 SMPL joints and ranks placements with the same
engine as :func:`imuplace.advice.rank`; only the score changes, so the v1
behaviour is untouched.
"""

import numpy as np

from . import advice, vids

# SMPL joint layout: 0 pelvis; 1/2 hips; 3/6/9 spine; 4/5 knees; 7/8 ankles;
# 13/14 collar; 16/17 shoulders; 18/19 elbows.
_FOCUS_WEIGHT = 3.0
_BASE_WEIGHT = 1.0

PRESETS = {
    'all_day': {
        'label': '全天候通用',
        'focus': (),
        'description': '全部评估关节等权，通用推荐。',
    },
    'running_gait': {
        'label': '跑步/下肢步态',
        'focus': (1, 2, 4, 5, 7, 8),
        'description': '下肢/骨盆/髋/膝/踝权重更高。',
    },
    'upper_fitness': {
        'label': '上肢健身/挥拍',
        'focus': (3, 6, 9, 13, 14, 16, 17, 18, 19),
        'description': '脊柱/胸/锁骨/肩/肘权重更高。',
    },
    'upper_rehab': {
        'label': '上肢康复追踪',
        'focus': (9, 13, 14, 16, 17, 18, 19),
        'description': '聚焦肩/肘/上躯干。',
    },
}


def weights(preset):
    """24-vector of joint weights; joints outside ``EVAL_JOINTS`` are 0."""
    if preset not in PRESETS:
        raise ValueError(f"unknown preset {preset!r}; choose from {sorted(PRESETS)}")
    w = np.zeros(vids.NUM_JOINTS, dtype=np.float64)
    w[vids.EVAL_JOINTS] = _BASE_WEIGHT
    w[list(PRESETS[preset]['focus'])] = _FOCUS_WEIGHT
    return w


def score_preset(mesh_transfer_loss, vertex_ids, preset):
    """Weighted mean transfer loss for one device set under ``preset``."""
    w = weights(preset)
    losses = mesh_transfer_loss[:, list(vertex_ids)].min(axis=1)
    return float((losses * w).sum() / w.sum())


def rank_preset(mesh_transfer_loss, preset, dominant='right', k=(1, 2, 3, 4, 5, 6),
                top=5):
    """Top exact k-subsets per device count under one joint-weight preset."""
    rows = advice.rank_weighted(mesh_transfer_loss, weights(preset),
                               dominant=dominant, k=k, top=top)
    for row in rows:
        row['preset'] = preset
        row['preset_label'] = PRESETS[preset]['label']
    return rows


def recommendation_table(mesh_transfer_loss, presets=None, dominants=('right', 'left'),
                         k=(1, 2, 3, 4, 5, 6), top=5):
    """All presets x dominant hands x device counts, ready for CSV/JSON export."""
    presets = list(PRESETS) if presets is None else list(presets)
    rows = []
    for preset in presets:
        for dominant in dominants:
            rows.extend(rank_preset(mesh_transfer_loss, preset, dominant=dominant,
                                    k=k, top=top))
    return rows
