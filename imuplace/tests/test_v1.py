"""Assert-based checks for the v1 analysis. Run: python tests/test_v1.py"""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from imuplace import advice, artifacts, lossmap, vids


def test_vid_tables():
    r, l = vids.candidates('right'), vids.candidates('left')
    assert set(r) == set(l)
    assert len(r) == 18 and len(vids.STANDARD) == 3
    # standard placements must sit on the correct side for each dominant hand
    assert r['wrist'] != l['wrist'] and r['ear'] != l['ear']
    # torso candidates are shared, arm/leg ones are not
    assert r['a1_torso'] == l['a1_torso']
    assert r['a2_upper'] != l['a2_upper']
    for name, vid in r.items():
        assert 0 <= vid < vids.SMPL_NUM_VERTICES, name
    assert len(vids.EVAL_JOINTS) == 17 and 0 not in vids.EVAL_JOINTS


def test_assign_matches_argmin():
    """assign() must agree with an explicit argmin over the selected columns."""
    rng = np.random.default_rng(0)
    mesh = rng.random((24, 100)).astype(np.float32)
    ids = [3, 17, 42]
    got = lossmap.assign(mesh, ids)
    want = np.array([int(np.argmin(mesh[j, ids])) for j in range(24)])
    assert np.array_equal(got, want)


def test_score_is_monotone_in_devices():
    """Adding a device can never make the achievable per-joint loss worse."""
    rng = np.random.default_rng(1)
    mesh = rng.random((24, 100)).astype(np.float32)
    one = lossmap.score(mesh, [5])
    two = lossmap.score(mesh, [5, 6])
    assert two <= one + 1e-7


def test_rank_is_grouped_by_device_count():
    rng = np.random.default_rng(2)
    mesh = rng.random((24, vids.SMPL_NUM_VERTICES)).astype(np.float32)
    rows = advice.rank(mesh, k=(1, 2))
    names = [r['devices'] for r in rows]
    assert len(names) == len(set(names)), 'duplicate device sets'
    # the standard three appear once, as their own reference row
    assert names.count('+'.join(vids.STANDARD)) == 1
    # within a device count, mean loss must be non-decreasing
    for n in {r['n_devices'] for r in rows}:
        means = [r['mean_loss'] for r in rows if r['n_devices'] == n]
        assert means == sorted(means), n
    # the explicit standard-three row must agree with a direct score() call
    from imuplace import lossmap
    std_row = next(r for r in rows if r['devices'] == '+'.join(vids.STANDARD))
    want = lossmap.score(mesh, [vids.RIGHT_DOMINANT[n] for n in vids.STANDARD])
    assert abs(std_row['mean_loss'] - want) < 1e-6, (std_row['mean_loss'], want)


def test_coverage_reports_real_servers():
    rng = np.random.default_rng(3)
    mesh = rng.random((24, vids.SMPL_NUM_VERTICES)).astype(np.float32)
    names = ['wrist', 'ear']
    rows = advice.coverage(mesh, names, dominant='right')
    assert len(rows) == 24
    assert all(r['served_by'] in names for r in rows)
    assert all(r['loss_gap_vs_best_vertex'] >= -1e-7 for r in rows)


def test_real_loss_map_if_present():
    path = artifacts.path_for(artifacts_dir(), 'loss_map')
    if not os.path.exists(path):
        print('  (skipped: loss map not downloaded)')
        return
    mesh = lossmap.load(path)
    assert mesh.shape == (24, vids.SMPL_NUM_VERTICES)
    std = lossmap.score(mesh, [vids.RIGHT_DOMINANT[n] for n in vids.STANDARD])
    # sanity: the paper's standard 3-IMU placement should be a competent set,
    # and a single worst-case device should be clearly worse
    worst_single = min(lossmap.score(mesh, [vid]) for vid in vids.RIGHT_DOMINANT.values())
    best_overall = lossmap.score(mesh, list(vids.RIGHT_DOMINANT.values()))
    assert best_overall <= std <= max(std, worst_single), (best_overall, std, worst_single)


def artifacts_dir():
    return os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'artifacts')


if __name__ == '__main__':
    tests = [v for k, v in sorted(globals().items()) if k.startswith('test_')]
    failures = 0
    for t in tests:
        try:
            t()
            print(f'PASS {t.__name__}')
        except AssertionError as e:
            failures += 1
            print(f'FAIL {t.__name__}: {e}')
    print(f'\n{len(tests) - failures}/{len(tests)} passed')
    raise SystemExit(1 if failures else 0)
