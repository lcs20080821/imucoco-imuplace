"""Assert-based checks for the v2 engine (D1 / D2 / P5 + CLI).

Run: python tests/test_v2.py   (also collectable by pytest)
"""

import json
import os
import sys
import tempfile

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from imuplace import advice, artifacts, cli, lossmap, presets, tolerance, vids


def artifacts_dir():
    return os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                        'artifacts')


def real_loss_map():
    path = artifacts.path_for(artifacts_dir(), 'loss_map')
    return lossmap.load(path) if os.path.exists(path) else None


def have_smpl():
    return (os.path.exists(tolerance.DEFAULT_SMPL)
            or os.path.exists(tolerance.DEFAULT_NPY))


def test_smpl_v_template_without_chumpy():
    """v_template loads from the official .pkl with pickle+numpy only."""
    if not os.path.exists(tolerance.DEFAULT_SMPL):
        print('  (skipped: SMPL_MALE.pkl not present)')
        return
    assert 'chumpy' not in sys.modules
    missing_npy = os.path.join(tempfile.mkdtemp(), 'no_such_cache.npy')
    v = tolerance.load_v_template(npy_path=missing_npy)
    assert v.shape == (vids.SMPL_NUM_VERTICES, 3), v.shape
    assert np.isfinite(v).all()
    assert 'chumpy' not in sys.modules


def test_smpl_npy_cache_fallback():
    """A .npy cache is preferred when present and yields the same vertices."""
    if not have_smpl():
        print('  (skipped: SMPL_MALE.pkl / smpl_v_template.npy not present)')
        return
    v = tolerance.load_v_template()
    tmp = os.path.join(tempfile.mkdtemp(), 'smpl_v_template.npy')
    np.save(tmp, v)
    cached = tolerance.load_v_template(npy_path=tmp)
    assert np.array_equal(cached, v)


def test_tolerance_monotonicity():
    """5 cm worst >= 2 cm worst >= baseline; every neighborhood has vertices."""
    mesh = real_loss_map()
    if mesh is None or not have_smpl():
        print('  (skipped: loss map or SMPL not present)')
        return
    v = tolerance.load_v_template()
    rows = tolerance.tolerance_table(mesh)
    assert len(rows) == 2 * len(vids.candidates('right')) * 2  # hands x placements x radii
    by_key = {(r['dominant'], r['placement'], r['radius_m']): r for r in rows}
    for dominant in ('right', 'left'):
        for name in vids.candidates(dominant):
            r2 = by_key[(dominant, name, 0.02)]
            r5 = by_key[(dominant, name, 0.05)]
            assert r2['neighbor_count'] >= 1, name
            assert r5['neighbor_count'] >= r2['neighbor_count'], name
            assert r2['neighborhood_worst_loss'] >= r2['baseline_loss'] - 1e-9, name
            assert (r5['neighborhood_worst_loss']
                    >= r2['neighborhood_worst_loss'] - 1e-9), name
            # the mean over a neighborhood may dip slightly below the baseline
            # (a2_upper sits on a flat ridge), but the worst case never can.
            assert r2['max_delta'] >= -1e-9, name
            assert r2['max_pct_increase'] >= -1e-9, name
            assert r2['mean_delta'] <= r2['max_delta'] + 1e-9, name
            assert 0 <= r2['worst_affected_joint'] < vids.NUM_JOINTS


def test_marginal_gain_monotonicity():
    """Optimal loss never rises when one more IMU is added, k=1..6."""
    mesh = real_loss_map()
    if mesh is None:
        print('  (skipped: loss map not downloaded)')
        return
    rows = advice.marginal_gain(mesh, dominant='right')
    assert [r['k'] for r in rows] == [1, 2, 3, 4, 5, 6]
    losses = [r['mean_loss'] for r in rows]
    for before, after in zip(losses, losses[1:]):
        assert after <= before + 1e-9, losses
    for row in rows[1:]:
        assert row['delta_from_prev'] >= -1e-9
        assert row['pct_reduction_from_prev'] >= -1e-9
    assert rows[-1]['next_delta_loss'] is None
    for row in rows[:-1]:
        assert row['next_delta_loss'] >= -1e-9
    assert rows[0]['delta_vs_standard3'] == rows[0]['standard3_loss'] - rows[0]['mean_loss']


def test_preset_weights_are_valid():
    assert set(presets.PRESETS) == {'all_day', 'running_gait', 'upper_fitness', 'upper_rehab'}
    for name, spec in presets.PRESETS.items():
        w = presets.weights(name)
        assert w.shape == (vids.NUM_JOINTS,), name
        assert (w >= 0).all() and w.sum() > 0, name
        assert all(0 <= j < vids.NUM_JOINTS for j in spec['focus']), name
        assert all(j in vids.EVAL_JOINTS for j in spec['focus']), name
        if spec['focus']:
            assert w[list(spec['focus'])].min() > w[vids.EVAL_JOINTS].max() - 1e-12, name
        else:
            assert np.allclose(w[vids.EVAL_JOINTS], w[vids.EVAL_JOINTS][0]), name
    try:
        presets.weights('no_such_preset')
    except ValueError:
        pass
    else:
        raise AssertionError('unknown preset should raise')


def test_weighted_ranking_matches_enumerated_optimum():
    """rank_preset's rank-1 row is the exact weighted optimum and is sorted."""
    rng = np.random.default_rng(7)
    mesh = rng.random((vids.NUM_JOINTS, vids.SMPL_NUM_VERTICES)).astype(np.float32)
    for preset in presets.PRESETS:
        w = presets.weights(preset)
        rows = presets.rank_preset(mesh, preset, dominant='right', k=(1, 2, 3), top=4)
        for size in (1, 2, 3):
            sub = sorted((r for r in rows if r['k'] == size), key=lambda r: r['rank'])
            assert [r['rank'] for r in sub] == [1, 2, 3, 4], (preset, size)
            scores = [r['weighted_loss'] for r in sub]
            assert scores == sorted(scores), (preset, size)
            names, _, losses = advice.enumerate_subsets(mesh, 'right', size)
            best = float((losses @ w / w.sum()).min())
            assert abs(scores[0] - best) < 1e-6, (preset, size, scores[0], best)
            table = vids.candidates('right')
            direct = presets.score_preset(
                mesh, [table[n] for n in sub[0]['devices'].split('+')], preset)
            assert abs(direct - scores[0]) < 1e-6, (preset, size)


def test_cli_analyze_v2_generates_outputs():
    """Full pipeline on the real loss map + real SMPL, into a temp out dir."""
    mesh = real_loss_map()
    if mesh is None or not have_smpl():
        print('  (skipped: loss map or SMPL not present)')
        return
    tmp = tempfile.mkdtemp(prefix='imuplace_v2_')
    original = cli.default_out_dir
    cli.default_out_dir = lambda: tmp
    try:
        rc = cli.main(['analyze-v2', '--dominant', 'both',
                       '--k', '1', '2', '3', '4', '5', '6', '--top', '3'])
    finally:
        cli.default_out_dir = original
    assert rc == 0

    expected = ['tolerance_2cm_5cm.csv', 'tolerance_2cm_5cm.json',
                'marginal_gain.csv', 'marginal_gain.json', 'marginal_gain.png',
                'preset_recommendations.csv', 'preset_recommendations.json']
    for name in expected:
        path = os.path.join(tmp, name)
        assert os.path.exists(path) and os.path.getsize(path) > 0, name

    with open(os.path.join(tmp, 'tolerance_2cm_5cm.json'), encoding='utf-8') as f:
        tol_rows = json.load(f)
    assert len(tol_rows) == 72 and all(r['neighbor_count'] >= 1 for r in tol_rows)

    with open(os.path.join(tmp, 'marginal_gain.json'), encoding='utf-8') as f:
        marg_rows = json.load(f)
    assert len(marg_rows) == 12  # 2 hands x k=1..6
    for dominant in ('right', 'left'):
        losses = [r['mean_loss'] for r in marg_rows if r['dominant'] == dominant]
        assert losses == sorted(losses, reverse=True), dominant

    with open(os.path.join(tmp, 'preset_recommendations.json'), encoding='utf-8') as f:
        rec_rows = json.load(f)
    assert len(rec_rows) == 4 * 2 * 6 * 3  # presets x hands x k x top
    assert {r['preset'] for r in rec_rows} == set(presets.PRESETS)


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
