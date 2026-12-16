"""D1: how far a placement can drift before its transfer loss degrades.

Uses the SMPL rest-pose mesh vertices for real Euclidean neighborhoods. The
official ``SMPL_MALE.pkl`` is read with plain ``pickle`` + ``numpy``: the only
non-numpy objects it contains are scipy sparse matrices, which are stubbed out,
so neither ``chumpy`` nor ``scipy`` is imported.
"""

import os
import pickle

import numpy as np

from . import vids

HERE = os.path.dirname(os.path.abspath(__file__))
PROJECT = os.path.dirname(HERE)
DEFAULT_SMPL = os.path.join(PROJECT, 'vendor', 'IMUCoCo', 'smpl', 'SMPL_MALE.pkl')
DEFAULT_NPY = os.path.join(PROJECT, 'artifacts', 'smpl_v_template.npy')

_CACHE = {}


class _Opaque:
    """Stand-in for scipy sparse matrices; their content is unused here."""
    def __init__(self, *args, **kwargs):
        pass

    def __setstate__(self, state):
        pass


class _Unpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if module.startswith('scipy.sparse'):
            return _Opaque
        return super().find_class(module, name)


def load_v_template(path=DEFAULT_SMPL, npy_path=DEFAULT_NPY):
    """Rest-pose vertices, shape (6890, 3) in meters.

    Reads the ``.npy`` cache when present (faster, no 127 MB unpickle), else the
    official pickled model. Cached in memory per path.
    """
    if os.path.exists(npy_path):
        key = ('npy', npy_path)
        if key not in _CACHE:
            _CACHE[key] = np.load(npy_path).astype(np.float64)
        v = _CACHE[key]
    else:
        key = ('pkl', path)
        if key not in _CACHE:
            with open(path, 'rb') as f:
                model = _Unpickler(f, encoding='latin1').load()
            _CACHE[key] = np.asarray(model['v_template'], dtype=np.float64)
        v = _CACHE[key]

    if v.shape != (vids.SMPL_NUM_VERTICES, 3):
        raise ValueError(f"expected v_template of shape (6890, 3), got {v.shape}")
    if not np.isfinite(v).all():
        raise ValueError("v_template contains non-finite values")
    return v


def neighbors(v_template, vertex, radius):
    """Vertex ids within Euclidean ``radius`` of ``vertex`` (self included)."""
    d = np.linalg.norm(v_template - v_template[vertex], axis=1)
    return np.nonzero(d <= radius)[0]


def placement_tolerance(mesh_transfer_loss, v_template, dominant='right',
                        radii=(0.02, 0.05), joints=None):
    """Per-placement, per-radius loss change when the sensor lands nearby.

    ``baseline`` is the placement's own mean transfer loss over ``joints``.
    ``neighborhood_mean`` / ``neighborhood_worst`` are the mean / max of that
    same score over the vertices inside the radius. ``worst_affected_joint`` is
    the joint whose mean loss rises most across the neighborhood.
    """
    joints = vids.EVAL_JOINTS if joints is None else list(joints)
    rows = []
    for name, vid in vids.candidates(dominant).items():
        base = mesh_transfer_loss[joints, vid].astype(np.float64)
        baseline = float(base.mean())
        for radius in radii:
            nb = neighbors(v_template, vid, radius)
            sub = mesh_transfer_loss[np.ix_(joints, nb)].astype(np.float64)
            per_vertex = sub.mean(axis=0)          # score if worn at each neighbor
            nb_mean = float(per_vertex.mean())
            nb_worst = float(per_vertex.max())
            mean_delta = nb_mean - baseline
            max_delta = nb_worst - baseline
            per_joint_delta = sub.mean(axis=1) - base
            worst_joint = joints[int(np.argmax(per_joint_delta))]
            rows.append({
                'dominant': dominant,
                'placement': name,
                'vertex': int(vid),
                'radius_m': float(radius),
                'neighbor_count': int(nb.size),
                'baseline_loss': baseline,
                'neighborhood_mean_loss': nb_mean,
                'neighborhood_worst_loss': nb_worst,
                'mean_delta': mean_delta,
                'max_delta': max_delta,
                'mean_pct_increase': _pct(mean_delta, baseline),
                'max_pct_increase': _pct(max_delta, baseline),
                'worst_affected_joint': worst_joint,
            })
    return rows


def tolerance_table(mesh_transfer_loss, dominants=('right', 'left'),
                    radii=(0.02, 0.05), joints=None, v_template=None):
    """D1 rows for both dominant hands (``v_template`` loaded once)."""
    v_template = load_v_template() if v_template is None else v_template
    rows = []
    for dominant in dominants:
        rows.extend(placement_tolerance(
            mesh_transfer_loss, v_template, dominant, radii, joints))
    return rows


def _pct(delta, baseline):
    return 100.0 * delta / baseline if baseline else float('nan')
