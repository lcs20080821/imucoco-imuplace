"""Phase 2.4 checks for the single-page advisor export.

Run: python tests/test_html.py   (also collectable by pytest)
"""

import json
import os
import re
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from imuplace import cli, presets, vids, web_export


def here():
    return os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def artifacts_dir():
    return os.path.join(here(), 'artifacts')


def loss_map_path():
    return os.path.join(artifacts_dir(), 'all_error_loss_map.pth')


def have_inputs():
    return (os.path.exists(loss_map_path())
            and os.path.exists(web_export.tolerance.DEFAULT_SMPL))


def payload_of(html):
    """Extract and parse the embedded JSON blob (the page's only data source)."""
    m = re.search(r'<script id="payload" type="application/json">(.*?)</script>',
                  html, re.S)
    assert m, 'embedded payload script missing'

    def reject_nonfinite(tok):
        raise AssertionError(f'non-JSON constant {tok!r} would break browser JSON.parse')

    return json.loads(m.group(1).replace('<\\/', '</'),
                      parse_constant=reject_nonfinite)


def export_to_tmp(phase1=None):
    tmp = tempfile.mkdtemp(prefix='imuplace_html_')
    out = os.path.join(tmp, 'imuplace_advisor.html')
    web_export.export_html(out=out, loss_map=loss_map_path(), phase1=phase1)
    with open(out, encoding='utf-8') as f:
        return out, f.read()


def test_no_external_dependencies():
    """The page must open from file:// -- no CDN, no fetch, no remote fonts."""
    if not have_inputs():
        print('  (skipped: loss map or SMPL missing)')
        return
    _, html = export_to_tmp()
    assert len(html) > 20000
    assert '<script src="http' not in html
    assert "<script src='http" not in html
    assert not re.search(r'<link[^>]+href=["\']https?://', html)
    assert '@import' not in html
    assert 'fetch(' not in html
    assert 'XMLHttpRequest' not in html
    # Allow W3C XML/XHTML/SVG/MathML/XLink namespace URIs and static console
    # error-doc strings embedded inside ReactDOM / GSAP bundles.
    cleaned = html
    for ns in (
        'http://www.w3.org/2000/svg',
        'http://www.w3.org/1999/xhtml',
        'http://www.w3.org/1998/Math/MathML',
        'http://www.w3.org/1999/xlink',
        'http://www.w3.org/XML/1998/namespace',
        'https://react.dev/errors/',
        'https://gsap.com',
    ):
        cleaned = cleaned.replace(ns, '')
    assert 'http://' not in cleaned
    assert 'https://' not in cleaned
    assert html.lstrip().lower().startswith('<!doctype html>')
    assert html.count('<html') == 1 and html.count('</html>') == 1


def test_payload_shape():
    """18 candidates, 24 joints, 4 presets, 72 D1 cells, 12 D2 rows."""
    if not have_inputs():
        print('  (skipped: loss map or SMPL missing)')
        return
    _, html = export_to_tmp()
    p = payload_of(html)

    assert p['meta']['n_joints'] == 24
    assert p['meta']['n_candidates'] == 18
    assert p['meta']['thresholds']['green'] < p['meta']['thresholds']['yellow']

    for dominant in ('right', 'left'):
        cand = p['candidates'][dominant]
        assert len(cand) == 18, dominant
        for name, c in cand.items():
            assert len(c['pos']) == 3, name
            assert c['group'] in ('standard', 'upper', 'lower', 'torso'), name
            assert len(p['transfers'][dominant][name]) == 24, name
        assert len(p['dense'][dominant]) == 24

    assert len(p['joints']['coords']) == 24
    assert len(p['joints']['names']) == 24
    assert p['joints']['ignored'] == vids.IGNORED_JOINTS
    assert len(p['joints']['parents']) == 24
    assert len(p['floor']) == 24

    assert set(p['presets']) == set(presets.PRESETS)
    for name, spec in p['presets'].items():
        assert len(spec['weights']) == 24, name

    # D1: 2 hands x 18 placements x 2 radii
    cells = 0
    for dominant, placements in p['tolerance'].items():
        assert len(placements) == 18, dominant
        for name, cell in placements.items():
            for key in ('r2', 'r5'):
                assert key in cell, (dominant, name, key)
                assert 0 <= cell[key]['worst'] < 24
            cells += 2
    assert cells == 72, cells

    # D2: 2 hands x k=1..6
    assert len(p['marginal']) == 12
    for dominant in ('right', 'left'):
        rows = sorted((r for r in p['marginal'] if r['dominant'] == dominant),
                      key=lambda r: r['k'])
        assert [r['k'] for r in rows] == [1, 2, 3, 4, 5, 6]
        losses = [r['mean_loss'] for r in rows]
        assert losses == sorted(losses, reverse=True), (dominant, losses)
        assert rows[-1]['next_delta_loss'] is None

    # preset recommendations: 4 presets x 2 hands x 6 sizes x 3 ranks
    assert len(p['preset_recs']) == 4 * 2 * 6 * 3
    assert {r['preset'] for r in p['preset_recs']} == set(presets.PRESETS)


def test_phase1_pending_by_default():
    """With no Phase 1 outputs, the page carries the pending notice and no data."""
    if not have_inputs():
        print('  (skipped: loss map or SMPL missing)')
        return
    missing = os.path.join(tempfile.mkdtemp(), 'absent_phase1_summary.json')
    _, html = export_to_tmp(phase1=missing)
    p = payload_of(html)
    assert p['phase1'] is None
    assert p['pending'] in html
    assert 'Phase 1 真实 GAE 数据待同步' in html


def test_phase1_mock_ingestion():
    """A mock phase1_summary.json is embedded and exposes the overlay curve."""
    if not have_inputs():
        print('  (skipped: loss map or SMPL missing)')
        return
    summary = {
        'generated_at': '2026-12-09T12:00:00',
        'torch': '2.9.0',
        'cuda': '12.8',
        'gpu': 'NVIDIA RTX 3060',
        'official_hpe': {'mean_GAE_by_focus': {'Upper': 18.31, 'Lower': 13.21}},
        'ablation': {
            'files_per_focus': {'Upper': 2, 'Lower': 2, 'Torso': 2},
            'correlations': {'all': {'n': 9, 'pearson_loss_vs_GAE': 0.81,
                                     'spearman_loss_vs_GAE': 0.78}},
            'table': [
                {'focus': 'Overall', 'k': 1, 'devices': 'a2_torso',
                 'tags': 'pooled', 'mean_loss': 0.0870, 'GlobalAngularError': 21.4},
                {'focus': 'Overall', 'k': 3, 'devices': 'mixed',
                 'tags': 'pooled', 'mean_loss': 0.0797, 'GlobalAngularError': 18.9},
                {'focus': 'Torso', 'k': 3, 'devices': 'pocket+a4_upper+a2_torso',
                 'tags': 'imuplace_rec', 'mean_loss': 0.0797,
                 'GlobalAngularError': 18.4},
                {'focus': 'Torso', 'k': 3, 'devices': 'wrist+pocket+ear',
                 'tags': 'paper_standard', 'mean_loss': 0.0801,
                 'GlobalAngularError': 19.2},
            ],
        },
        'benchmark': {
            'table': [
                {'device': 'cpu', 'k': 3, 'seq_len': 60,
                 'latency_ms_per_seq_mean': 51.2, 'effective_fps': 1171.9,
                 'peak_vram_mb': float('nan')},
                {'device': 'cuda', 'k': 3, 'seq_len': 60,
                 'latency_ms_per_seq_mean': 3.4, 'effective_fps': 17647.1,
                 'peak_vram_mb': 812.0},
            ],
        },
    }
    tmp = tempfile.mkdtemp(prefix='imuplace_phase1_')
    path = os.path.join(tmp, 'phase1_summary.json')
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(summary, f, ensure_ascii=False)

    out, html = export_to_tmp(phase1=path)
    p = payload_of(html)
    assert p['phase1'] and p['phase1']['available']
    assert p['phase1']['gpu'] == 'NVIDIA RTX 3060'
    assert len(p['phase1']['overall']) == 2
    assert p['phase1']['overall'][0]['k'] == 1
    assert len(p['phase1']['benchmark']['table']) == 2
    # ``pending`` stays in the payload as the JS fallback text; the panel picks
    # the data branch whenever ``available`` is true.
    assert p['phase1']['source'] == 'phase1_summary.json'
    assert p['pending'] in html


def test_phase1_csv_fallback():
    """ablation_real_gae.csv / edge_benchmark.csv load when the summary is absent."""
    if not have_inputs():
        print('  (skipped: loss map or SMPL missing)')
        return
    tmp = tempfile.mkdtemp(prefix='imuplace_phase1csv_')
    with open(os.path.join(tmp, 'ablation_real_gae.csv'), 'w', encoding='utf-8') as f:
        f.write('focus,k,devices,tags,mean_loss,GlobalAngularError\n'
                'Overall,1,a2_torso,pooled,0.087,21.4\n'
                'Overall,2,pocket+a2_torso,pooled,0.0764,20.1\n')
    with open(os.path.join(tmp, 'edge_benchmark.csv'), 'w', encoding='utf-8') as f:
        f.write('device,k,seq_len,latency_ms_per_seq_mean,effective_fps,peak_vram_mb\n'
                'cpu,1,60,40.1,1496.2,\n')
    p = web_export.load_phase1(os.path.join(tmp, 'phase1_summary.json'))
    assert p and p['available'] and p['source'] == 'phase1 CSV'
    assert [r['k'] for r in p['overall']] == [1, 2]
    assert len(p['benchmark']['table']) == 1


def test_export_html_cli():
    """``cli export-html`` writes the page and reports its size."""
    if not have_inputs():
        print('  (skipped: loss map or SMPL missing)')
        return
    tmp = tempfile.mkdtemp(prefix='imuplace_html_cli_')
    out = os.path.join(tmp, 'advisor.html')
    original_out = web_export.DEFAULT_OUT
    original_phase1 = web_export.DEFAULT_PHASE1
    web_export.DEFAULT_OUT = out
    web_export.DEFAULT_PHASE1 = os.path.join(tmp, 'no_phase1.json')
    try:
        rc = cli.main(['export-html'])
    finally:
        web_export.DEFAULT_OUT = original_out
        web_export.DEFAULT_PHASE1 = original_phase1
    assert rc == 0
    assert os.path.exists(out) and os.path.getsize(out) > 20000
    with open(out, encoding='utf-8') as f:
        p = payload_of(f.read())
    assert len(p['candidates']['right']) == 18


def test_loss_map_read_without_torch():
    """The numpy zip reader agrees with torch's loader on the real artifact."""
    if not os.path.exists(loss_map_path()):
        print('  (skipped: loss map not downloaded)')
        return
    import numpy as np

    from imuplace import lossmap
    fast = web_export.load_loss_map(loss_map_path())
    ref = lossmap.load(loss_map_path())
    assert fast.shape == (24, vids.SMPL_NUM_VERTICES)
    assert np.array_equal(fast, ref)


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
