"""SMPL vertex id tables for the IMUCoCo candidate placements.

Copied verbatim from the official repo's ``utils/imu_config.py``. It is copied
rather than imported because that module builds an SMPL body model at import
time (needs SMPL_MALE.pkl, registration-gated), which the loss-map analysis does
not otherwise require.
"""

# SMPL vertex ids. Index space matches the loss map's 6890 columns.
RIGHT_DOMINANT = {
    'ear': 534,        # left ear
    'pocket': 847,     # left pocket
    'wrist': 5431,     # right wrist

    'a1_upper': 5336,  # right upper arm, just below shoulder
    'a2_upper': 4850,  # right upper arm, middle
    'a3_upper': 5208,  # right upper arm, just above elbow
    'a4_upper': 5039,  # right lower arm, just below elbow
    'a5_upper': 5673,  # right hand

    'a1_lower': 3134,  # left upper leg, just below hip
    'a2_lower': 1186,  # left upper leg, just above knee
    'a3_lower': 1175,  # left lower leg, just below knee
    'a4_lower': 1120,  # left lower leg, just above ankle
    'a5_lower': 3365,  # left foot

    'a1_torso': 3171,  # just below neck
    'a2_torso': 3496,  # upper chest
    'a3_torso': 3079,  # mid chest
    'a4_torso': 3509,  # abdomen
    'a5_torso': 3160,  # belt
}

LEFT_DOMINANT = {
    'ear': 3973,       # right ear
    'pocket': 4334,    # right pocket
    'wrist': 1962,     # left wrist

    'a1_upper': 1831,
    'a2_upper': 2822,
    'a3_upper': 1682,
    'a4_upper': 1601,
    'a5_upper': 2213,

    'a1_lower': 6555,
    'a2_lower': 4672,
    'a3_lower': 4661,
    'a4_lower': 4606,
    'a5_lower': 6765,

    'a1_torso': 3171,
    'a2_torso': 3496,
    'a3_torso': 3079,
    'a4_torso': 3509,
    'a5_torso': 3160,
}

STANDARD = ['wrist', 'pocket', 'ear']

# The paper's pose metric ignores root, wrists, fingers and toes (DiffusionPoser
# convention), so placement quality should be judged on the same 17 joints.
IGNORED_JOINTS = [0, 10, 11, 20, 21, 22, 23]
EVAL_JOINTS = [j for j in range(24) if j not in IGNORED_JOINTS]

SMPL_NUM_VERTICES = 6890
NUM_JOINTS = 24


def candidates(dominant: str) -> dict:
    """Name -> SMPL vertex id, insertion-ordered: standard three, then a1..a5 per region."""
    if dominant == 'right':
        return dict(RIGHT_DOMINANT)
    if dominant == 'left':
        return dict(LEFT_DOMINANT)
    raise ValueError(f"dominant must be 'right' or 'left', got {dominant!r}")


def group_of(name: str) -> str:
    """Coarse body region used for reporting."""
    if name in STANDARD:
        return 'standard'
    return name.split('_', 1)[1]
