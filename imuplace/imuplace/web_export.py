"""Phase 2.4: one self-contained HTML page = products A + B + C.

All numbers are precomputed here from the official loss map and baked into
``out/imuplace_advisor.html``; the page only filters and colours. No server, no
CDN, no ``fetch()`` -- it opens straight from ``file://``.

Phase 1 (real GAE / edge benchmark) is optional. When
``out/phase1/phase1_summary.json`` (or its two CSVs) exists it is embedded;
otherwise the page shows a pending notice instead of stale numbers.

Deliberately torch-free: the loss map is read as a raw float32 ArrayStorage out
of the ``.pth`` zip, so exporting needs numpy only.
"""

import csv
import json
import math
import os
import zipfile
from datetime import datetime

import numpy as np

from . import advice, presets, tolerance, vids

HERE = os.path.dirname(os.path.abspath(__file__))
PROJECT = os.path.dirname(HERE)

DEFAULT_OUT = os.path.join(PROJECT, 'out', 'imuplace_advisor.html')
DEFAULT_PHASE1 = os.path.join(PROJECT, 'out', 'phase1', 'phase1_summary.json')
DEFAULT_REPLAY_3D = os.path.join(PROJECT, 'out', 'phase3', 'replay_3d.json')
DIST_TEMPLATE = os.path.join(PROJECT, 'web', 'dist', 'index.html')

_SMPL_MESH_CACHE = {}

# Credibility bands on the transfer loss (lower = more real measurement
# support). Calibrated on the official map: the k=3 optimum spans 0.022-0.167,
# so 0.06 separates "served well" from "served weakly" and 0.12 marks joints
# the downstream model largely has to invent.
GREEN_MAX = 0.06
YELLOW_MAX = 0.12

PENDING = 'Phase 1 真实 GAE 数据待同步，点击刷新导出即可嵌入'

JOINT_NAMES = [
    'Pelvis', 'L_Hip', 'R_Hip', 'Spine1', 'L_Knee', 'R_Knee', 'Spine2',
    'L_Ankle', 'R_Ankle', 'Spine3', 'L_Foot', 'R_Foot', 'Neck', 'L_Collar',
    'R_Collar', 'Head', 'L_Shoulder', 'R_Shoulder', 'L_Elbow', 'R_Elbow',
    'L_Wrist', 'R_Wrist', 'L_Hand', 'R_Hand',
]

# SMPL kinematic tree (kintree_table row 0), root = -1.
PARENTS = [-1, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 9, 9, 12, 13, 14, 16, 17,
           18, 19, 20, 21]


def load_loss_map(path):
    """(24, 6890) float32 from the torch zip container, numpy only.

    shortcut: reads ``<tensor>/data/0`` as little-endian float32, which is what
    torch.save wrote for this artifact; anything else falls back to torch.
    """
    try:
        with zipfile.ZipFile(path) as z:
            member = next(n for n in z.namelist()
                          if n.endswith('/data/0') and '/.data/' not in n)
            a = np.frombuffer(z.read(member), dtype='<f4')
        if a.size == vids.NUM_JOINTS * vids.SMPL_NUM_VERTICES:
            return a.reshape(vids.NUM_JOINTS, vids.SMPL_NUM_VERTICES).copy()
    except (OSError, zipfile.BadZipFile, StopIteration):
        pass
    from . import lossmap
    return lossmap.load(path)


def _r(v, n=5):
    if v is None:
        return None
    f = float(v)
    return None if not math.isfinite(f) else round(f, n)


def _json_safe(obj):
    """Replace non-finite floats (NaN/Inf) with None so JSON.parse never fails."""
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, dict):
        return {k: _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_json_safe(v) for v in obj]
    return obj


def _tolerance_payload(rows):
    """Trim the 72 D1 rows to what the page shows, keyed dominant -> placement."""
    out = {}
    for row in rows:
        dom = out.setdefault(row['dominant'], {})
        cell = dom.setdefault(row['placement'], {
            'vid': row['vertex'], 'base': _r(row['baseline_loss'])})
        cell['r2' if row['radius_m'] < 0.035 else 'r5'] = {
            'pct': _r(row['max_pct_increase'], 3),
            'pct_mean': _r(row['mean_pct_increase'], 3),
            'nb': row['neighbor_count'],
            'worst': row['worst_affected_joint'],
        }
    return out


def _marginal_payload(rows):
    keep = ('dominant', 'k', 'devices', 'mean_loss', 'max_joint_loss',
            'worst_joint', 'delta_from_prev', 'pct_reduction_from_prev',
            'next_delta_loss', 'next_pct_reduction', 'standard3_loss',
            'delta_vs_standard3', 'pct_delta_vs_standard3')
    return [{k: (_r(v) if isinstance(v, float) else v) for k, v in row.items()
             if k in keep} for row in rows]


def _num(v):
    try:
        return None if v in (None, '') else float(v)
    except (TypeError, ValueError):
        return None


def _phase1_payload(summary):
    """Normalise phase1_summary.json into what the panel renders."""
    out = {
        'available': True,
        'generated_at': summary.get('generated_at'),
        'torch': summary.get('torch'),
        'cuda': summary.get('cuda'),
        'gpu': summary.get('gpu'),
        'source': 'phase1_summary.json',
    }
    off = summary.get('official_hpe') or {}
    out['official_hpe'] = {'mean_GAE_by_focus': off.get('mean_GAE_by_focus')}
    abl = summary.get('ablation') or {}
    table = abl.get('table') or []
    out['ablation'] = {'table': table, 'correlations': abl.get('correlations'),
                       'files_per_focus': abl.get('files_per_focus')}
    bench = summary.get('benchmark') or {}
    out['benchmark'] = {'table': bench.get('table') or []}
    # Pooled k-curve for the D2 overlay: the pooled "Overall" rows.
    overall = sorted(
        ({'k': int(r['k']), 'mean_loss': _num(r.get('mean_loss')),
          'gae': _num(r.get('GlobalAngularError'))}
         for r in table
         if str(r.get('focus')) == 'Overall' and _num(r.get('k')) is not None),
        key=lambda r: r['k'])
    out['overall'] = overall
    return out


def _phase1_from_csv(phase1_path):
    """Fallback: the run may have died before writing the summary."""
    d = os.path.dirname(os.path.abspath(phase1_path))
    abl_csv = os.path.join(d, 'ablation_real_gae.csv')
    bench_csv = os.path.join(d, 'edge_benchmark.csv')
    if not (os.path.exists(abl_csv) or os.path.exists(bench_csv)):
        return None
    out = {'available': True, 'generated_at': None, 'torch': None, 'gpu': None,
           'cuda': None, 'source': 'phase1 CSV', 'official_hpe': {},
           'ablation': {'table': [], 'correlations': None},
           'benchmark': {'table': []}, 'overall': []}

    def read(path):
        with open(path, encoding='utf-8-sig', newline='') as f:
            return list(csv.DictReader(f))

    if os.path.exists(abl_csv):
        table = read(abl_csv)
        out['ablation']['table'] = table
        out['overall'] = sorted(
            ({'k': int(r['k']), 'mean_loss': _num(r.get('mean_loss')),
              'gae': _num(r.get('GlobalAngularError'))}
             for r in table
             if r.get('focus') == 'Overall' and _num(r.get('k')) is not None),
            key=lambda r: r['k'])
    if os.path.exists(bench_csv):
        out['benchmark']['table'] = read(bench_csv)
    return out


def load_phase1(path):
    if path and os.path.exists(path):
        with open(path, encoding='utf-8') as f:
            return _phase1_payload(json.load(f))
    if path:
        return _phase1_from_csv(path)
    return None


def _joint_coords():
    """Rest-pose joint centres in meters, from the SMPL ``J`` table.

    Same scipy-stubbing unpickler as :mod:`imuplace.tolerance`, so the skeleton
    drawn in the page matches the vertices the loss map indexes.
    """
    with open(tolerance.DEFAULT_SMPL, 'rb') as f:
        model = tolerance._Unpickler(f, encoding='latin1').load()
    j = np.asarray(model['J'], dtype=np.float64)
    if j.shape != (vids.NUM_JOINTS, 3):
        raise ValueError(f"expected 24 joints, got {j.shape}")
    return [[round(float(c), 4) for c in p] for p in j]


def smpl_mesh(path=None):
    """Rest-pose SMPL mesh as flat ``v`` / ``f`` lists, numpy only.

    ``v`` is the (6890, 3) ``v_template`` in the same coordinate frame as
    ``joints.coords`` (the model's ``J``) and ``candidates[*][name].pos``
    (both sampled from this file), so a 3D viewer can draw the mesh around the
    replay skeleton without any transform.  Faces are 0-based triangles.
    """
    path = tolerance.DEFAULT_SMPL if path is None else path
    if path in _SMPL_MESH_CACHE:
        return _SMPL_MESH_CACHE[path]
    with open(path, 'rb') as f:
        model = tolerance._Unpickler(f, encoding='latin1').load()
    v = np.asarray(model['v_template'], dtype=np.float64)
    faces = np.asarray(model['f'])
    if v.shape != (vids.SMPL_NUM_VERTICES, 3):
        raise ValueError(f"expected v_template (6890, 3), got {v.shape}")
    if faces.ndim != 2 or faces.shape[1] != 3:
        raise ValueError(f"expected triangle faces (N, 3), got {faces.shape}")
    out = {
        'v': [round(float(x), 4) for x in v.ravel()],
        'f': [int(x) for x in faces.ravel()],
    }
    _SMPL_MESH_CACHE[path] = out
    return out


def load_replay_3d(path=None):
    """Phase-3 3D joint replay JSON, or ``None`` when the export is absent.

    Written by ``scripts/render_skeleton_replay.py --export-3d-json``; all
    non-finite floats are cleaned so the page's ``JSON.parse`` never fails.
    """
    path = DEFAULT_REPLAY_3D if path is None else path
    if not path or not os.path.exists(path):
        return None
    with open(path, encoding='utf-8') as f:
        return _json_safe(json.load(f))


def build_payload(loss_map_path, phase1_path=None, v_template=None,
                  replay_3d_path=None):
    """Everything the page needs, already rounded and trimmed."""
    mesh = load_loss_map(loss_map_path)
    v = tolerance.load_v_template() if v_template is None else v_template

    tol_rows = tolerance.tolerance_table(mesh, v_template=v)
    marg_rows = []
    for dominant in ('right', 'left'):
        marg_rows.extend(advice.marginal_gain(mesh, dominant=dominant))

    candidates, transfers, dense = {}, {}, {}
    for dominant in ('right', 'left'):
        table = vids.candidates(dominant)
        candidates[dominant] = {
            name: {'vid': int(vid),
                   'pos': [round(float(c), 4) for c in v[vid]],
                   'group': vids.group_of(name)}
            for name, vid in table.items()}
        cols = [table[n] for n in table]
        transfers[dominant] = {
            name: [_r(x) for x in mesh[:, vid]] for name, vid in table.items()}
        dense[dominant] = [_r(x) for x in mesh[:, cols].min(axis=1)]

    recs = [{
        'preset': row['preset'], 'dominant': row['dominant'],
        'k': row['k'], 'rank': row['rank'], 'devices': row['devices'],
        'weighted_loss': _r(row['weighted_loss']),
        'mean_loss': _r(row['mean_loss']),
    } for row in presets.recommendation_table(mesh, top=3)]

    std3 = {row['dominant']: {'loss': _r(row['standard3_loss']),
                              'devices': '+'.join(vids.STANDARD)}
            for row in marg_rows}

    return {
        'meta': {
            'generated_at': datetime.now().isoformat(timespec='seconds'),
            'loss_map': os.path.basename(loss_map_path),
            'n_joints': vids.NUM_JOINTS,
            'n_candidates': len(vids.candidates('right')),
            'thresholds': {'green': GREEN_MAX, 'yellow': YELLOW_MAX},
        },
        'joints': {
            'names': JOINT_NAMES,
            'coords': _joint_coords(),
            'ignored': list(vids.IGNORED_JOINTS),
            'parents': PARENTS,
        },
        'candidates': candidates,
        'transfers': transfers,
        'dense': dense,
        'floor': [_r(x) for x in mesh.min(axis=1)],
        'tolerance': _tolerance_payload(tol_rows),
        'marginal': _marginal_payload(marg_rows),
        'presets': {name: {'label': spec['label'],
                           'description': spec['description'],
                           'focus': list(spec['focus']),
                           'weights': [_r(w, 3) for w in presets.weights(name)]}
                    for name, spec in presets.PRESETS.items()},
        'preset_recs': recs,
        'standard3': std3,
        'smpl_mesh': smpl_mesh(),
        'replay_3d': load_replay_3d(replay_3d_path),
        'phase1': load_phase1(phase1_path),
        'pending': PENDING,
    }


def _page_template():
    """The Vite singlefile build when it is ready, else the inline fallback.

    The parallel Wave-2 build writes ``web/dist/index.html`` with a
    ``__PAYLOAD__`` placeholder; until then (or if the build lost the marker)
    the self-contained template below is used, so ``export-html`` always works.
    """
    try:
        with open(DIST_TEMPLATE, encoding='utf-8') as f:
            html = f.read()
    except OSError:
        return _TEMPLATE
    return html if '__PAYLOAD__' in html else _TEMPLATE


def render(payload):
    """Inline the payload into the page template."""
    blob = json.dumps(_json_safe(payload), ensure_ascii=False,
                      separators=(',', ':'), allow_nan=False)
    blob = blob.replace('</', '<\\/')
    return _page_template().replace('__PAYLOAD__', blob)


def export_html(out=None, loss_map=None, phase1=None, v_template=None):
    """Bake the advisor page. Returns the written path."""
    from .artifacts import path_for
    loss_map = loss_map or path_for(
        os.path.join(PROJECT, 'artifacts'), 'loss_map')
    phase1 = DEFAULT_PHASE1 if phase1 is None else phase1
    out = DEFAULT_OUT if out is None else out

    payload = build_payload(loss_map, phase1_path=phase1, v_template=v_template)
    html = render(payload)
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    with open(out, 'w', encoding='utf-8', newline='\n') as f:
        f.write(html)
    return out


_TEMPLATE = r'''<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>IMUCoCo 佩戴顾问</title>
<style>
:root{
  --bg:#0a0f1a; --panel:#111827; --panel2:#0f172a; --line:#1f2a3c;
  --ink:#e5ecf6; --dim:#93a4bd; --faint:#64748b;
  --green:#22c55e; --yellow:#eab308; --red:#ef4444; --mute:#475569;
  --accent:#38bdf8; --accent2:#a78bfa;
}
*{box-sizing:border-box}
html,body{margin:0}
body{background:var(--bg);color:var(--ink);
  font:14px/1.5 "Segoe UI","Microsoft YaHei",system-ui,sans-serif;}
h1,h2,h3{margin:0;font-weight:600}
.mono{font-family:"Cascadia Mono",Consolas,monospace}
.wrap{max-width:1500px;margin:0 auto;padding:18px 22px 60px}
header{padding:6px 0 14px;border-bottom:1px solid var(--line);margin-bottom:16px}
header h1{font-size:21px;letter-spacing:.2px}
header h1 span{color:var(--faint);font-size:15px;font-weight:400}
.boundary{margin:10px 0 0;padding:9px 13px;border-left:3px solid var(--accent);
  background:rgba(56,189,248,.07);color:#cfe3f7;font-size:13px;border-radius:0 6px 6px 0}
.meta{margin-top:8px;color:var(--faint);font-size:12px;display:flex;gap:16px;flex-wrap:wrap}
.panel{background:var(--panel);border:1px solid var(--line);border-radius:10px;padding:14px 16px}
.layout{display:grid;grid-template-columns:352px minmax(0,1fr);gap:16px;align-items:start}
section.panel > h2{font-size:15px;margin-bottom:10px;display:flex;align-items:center;gap:8px}
.tag{font-size:11px;font-weight:500;color:var(--faint);border:1px solid var(--line);
  border-radius:999px;padding:1px 8px}
.sub{color:var(--dim);font-size:12px;margin:-4px 0 10px}
.row{display:flex;gap:8px;flex-wrap:wrap}
.row.tight{gap:5px}
button{font:inherit;font-size:12.5px;color:var(--ink);background:#1b2637;
  border:1px solid #2a3a52;border-radius:7px;padding:6px 10px;cursor:pointer;
  transition:.12s}
button:hover{background:#233248;border-color:#39506e}
button.on{background:#0e3a52;border-color:var(--accent);color:#d9f2ff}
button.ghost{background:transparent}
.seg{display:grid;grid-template-columns:1fr 1fr;gap:6px}
.seg button{padding:8px}
label.field{display:block;font-size:11.5px;color:var(--dim);margin:14px 0 6px;
  text-transform:uppercase;letter-spacing:.7px}
select{width:100%;font:inherit;font-size:13px;color:var(--ink);background:#0d1626;
  border:1px solid #2a3a52;border-radius:7px;padding:7px 9px}
.preset-desc{margin:6px 0 0;color:var(--dim);font-size:12px;min-height:32px}
.chips{display:flex;flex-direction:column;gap:8px;margin-top:4px}
#chipList{max-height:44vh;overflow:auto;padding-right:4px}
aside.panel{position:sticky;top:14px}
.grp{font-size:11px;color:var(--faint);letter-spacing:.6px;margin-bottom:3px}
.chip{display:flex;align-items:center;gap:7px;padding:5px 8px;border-radius:7px;
  border:1px solid var(--line);background:#0d1626;cursor:pointer;user-select:none}
.chip:hover{border-color:#39506e}
.chip .dot{width:9px;height:9px;border-radius:50%;border:1.5px solid #4a5c78;flex:none}
.chip.sel .dot{background:var(--accent);border-color:var(--accent);
  box-shadow:0 0 0 3px rgba(56,189,248,.15)}
.chip .nm{font-size:12.5px;flex:1}
.chip .vtx{font-size:10.5px;color:var(--faint)}
.chip .tol{font-size:10px;padding:1px 5px;border-radius:4px;background:#1a2436;color:var(--dim)}
.chip .tol.g{color:#86efac;background:rgba(34,197,94,.12)}
.chip .tol.y{color:#fde68a;background:rgba(234,179,8,.12)}
.chip .tol.r{color:#fca5a5;background:rgba(239,68,68,.14)}
.stage-wrap{display:grid;grid-template-columns:minmax(0,1fr) 268px;gap:14px}
svg.body{width:100%;height:auto;display:block;background:
  radial-gradient(ellipse at 50% 30%,#101c31 0%,#0b1220 70%);border-radius:8px;
  border:1px solid var(--line)}
.sil{fill:#243349;stroke:#3a4e6b;stroke-width:1}
.sil.soft{fill:#26364e;stroke:#3a4e6b}
.view-lbl{fill:#7c8ba3;font-size:14px;font-weight:600}
.view-lbl2{fill:#55647c;font-size:10.5px}
.pin{cursor:pointer}
.pin circle.hit{fill:transparent}
.pin circle.body{stroke-width:1.6;transition:.12s}
.pin text{font-size:9.5px;fill:#c7d5e8;pointer-events:none;paint-order:stroke;
  stroke:#0b1220;stroke-width:2.5px}
.joint{cursor:pointer}
.joint circle.core{stroke:#0b1220;stroke-width:1.2}
.joint circle.ring{fill:none;stroke-dasharray:2 2.4;stroke-width:1.3}
.joint text{font-size:9px;fill:#94a3b8;pointer-events:none;
  paint-order:stroke;stroke:#0b1220;stroke-width:2.5px}
.joint.ign text{fill:#5b6a80;font-size:8px}
.inspector{background:var(--panel2);border:1px solid var(--line);border-radius:8px;
  padding:12px 13px;font-size:12.5px;height:100%}
.inspector .big{font-size:16px;font-weight:600;margin:2px 0 2px}
.inspector .sub2{color:var(--faint);font-size:11px;margin-bottom:10px}
.kv{display:flex;justify-content:space-between;gap:10px;padding:4px 0;
  border-bottom:1px dashed #1c2738}
.kv:last-child{border-bottom:0}
.kv .k{color:var(--dim)}
.kv .v{font-family:"Cascadia Mono",Consolas,monospace;font-size:12px}
.badge{display:inline-block;font-size:11px;padding:2px 8px;border-radius:999px;
  border:1px solid transparent;margin-top:8px}
.badge.g{color:#86efac;background:rgba(34,197,94,.13);border-color:rgba(34,197,94,.3)}
.badge.y{color:#fde68a;background:rgba(234,179,8,.13);border-color:rgba(234,179,8,.3)}
.badge.r{color:#fca5a5;background:rgba(239,68,68,.13);border-color:rgba(239,68,68,.3)}
.badge.n{color:#94a3b8;background:#182234;border-color:#2a3a52}
.legend{display:flex;gap:14px;flex-wrap:wrap;margin-top:10px;font-size:11.5px;color:var(--dim)}
.legend i{width:10px;height:10px;border-radius:50%;display:inline-block;margin-right:5px;
  vertical-align:-1px}
.grid2{display:grid;grid-template-columns:minmax(0,1.15fr) minmax(0,1fr);gap:16px;margin-top:16px}
.gridD1{display:grid;grid-template-columns:repeat(auto-fill,minmax(178px,1fr));gap:9px}
.tcard{border:1px solid var(--line);border-radius:8px;padding:9px 11px;background:#0d1626}
.tcard.sel{border-color:#2f4a69}
.tcard .hd{display:flex;justify-content:space-between;align-items:baseline;gap:6px}
.tcard .nm{font-size:12.5px;font-weight:600}
.tcard .bl{font-size:10.5px;color:var(--faint);font-family:Consolas,monospace}
.tcard .metrics{display:flex;gap:5px;margin-top:7px}
.tcard .m{flex:1;text-align:center;border-radius:5px;padding:3px 2px;background:#121d2f}
.tcard .m b{display:block;font-size:12px;font-family:Consolas,monospace}
.tcard .m span{font-size:9.5px;color:var(--faint)}
.tcard .m.g b{color:#86efac}.tcard .m.y b{color:#fde68a}.tcard .m.r b{color:#fca5a5}
.tcard .ft{margin-top:6px;font-size:10.5px;color:var(--dim)}
.tcard.dim{opacity:.45}
table{width:100%;border-collapse:collapse;font-size:12px}
th,td{text-align:left;padding:5px 7px;border-bottom:1px solid #162133}
th{color:var(--faint);font-weight:500;font-size:11px;position:sticky;top:0;background:var(--panel2)}
td.num,th.num{text-align:right;font-family:"Cascadia Mono",Consolas,monospace}
tr.ign td{color:#5b6a80}
.scroll{max-height:344px;overflow:auto;border:1px solid var(--line);border-radius:8px}
.scroll table{border-collapse:separate;border-spacing:0}
.scroll thead th{background:#0e1829;z-index:1;box-shadow:inset 0 -1px 0 #162133}
svg.chart{width:100%;height:auto;display:block}
.chart .axis{stroke:#26344a;stroke-width:1}
.chart .grid{stroke:#172233;stroke-width:1}
.chart .tick{fill:#64748b;font-size:10px;font-family:Consolas,monospace}
.chart .lbl{fill:#a9b9cf;font-size:10.5px}
.chart .series{fill:none;stroke:var(--accent);stroke-width:2.4;stroke-linejoin:round}
.chart .series2{fill:none;stroke:var(--accent2);stroke-width:2;stroke-dasharray:5 3}
.chart .pt{fill:#0b1220;stroke:var(--accent);stroke-width:2}
.chart .pt2{fill:#0b1220;stroke:var(--accent2);stroke-width:2}
.chart .std{stroke:#94a3b8;stroke-width:1.2;stroke-dasharray:4 4}
.chart .ann{fill:#7dd3fc;font-size:10px;font-family:Consolas,monospace}
.chart .ann2{fill:#c4b5fd;font-size:10px;font-family:Consolas,monospace}
.notice{border:1px dashed #3b4c66;border-radius:8px;padding:14px 16px;background:#0d1626;
  color:var(--dim);font-size:13px}
.notice b{color:#fde68a;display:block;margin-bottom:5px;font-size:13.5px}
.notice code{display:inline-block;margin-top:8px;font-family:Consolas,monospace;
  font-size:11.5px;background:#0a1120;border:1px solid #22324a;border-radius:5px;
  padding:5px 8px;color:#9fd0f0}
.mini{font-size:11.5px;color:var(--faint);margin-top:8px}
#p1body table{max-width:820px}
#p1body .bars{max-width:820px}
.bars{display:flex;flex-direction:column;gap:6px;margin-top:8px}
.bar{display:flex;align-items:center;gap:8px;font-size:11.5px}
.bar .nm{width:118px;color:var(--dim);flex:none;font-family:Consolas,monospace;font-size:11px}
.bar .track{flex:1;height:13px;background:#101a2b;border-radius:4px;overflow:hidden}
.bar .fill{height:100%;border-radius:4px}
.bar .val{width:104px;text-align:right;color:var(--dim);font-family:Consolas,monospace;font-size:10.5px;flex:none}
details summary{cursor:pointer;color:var(--dim);font-size:12px;margin-top:10px}
.foot{margin-top:22px;color:#4d5c72;font-size:11.5px;line-height:1.7}
@media (max-width:1180px){.layout{grid-template-columns:1fr}.stage-wrap{grid-template-columns:1fr}
  .grid2{grid-template-columns:1fr}}
</style>
</head>
<body>
<div class="wrap">
<header>
  <h1>IMUCoCo 任意位置 IMU 佩戴顾问与可信度仿真系统 <span class="mono">(imuplace)</span></h1>
  <p class="boundary"><b>科学边界：</b>放哪都能工作，精度随位置变化；24 关节颜色为基于官方转移损失（24×6890）的静态部位可信度代理，非逐帧动态置信度。</p>
  <div class="meta" id="metaRow"></div>
</header>

<div class="layout">
  <aside class="panel">
    <h2>佩戴配置 <span class="tag">产品 A · 顾问</span><span class="tag">产品 B · 场景</span></h2>

    <label class="field">主导手</label>
    <div class="seg" id="domSeg">
      <button data-dom="right">右手主导 Right</button>
      <button data-dom="left">左手主导 Left</button>
    </div>

    <label class="field">场景预设（产品 B）</label>
    <select id="presetSel"></select>
    <p class="preset-desc" id="presetDesc"></p>

    <label class="field">一键应用</label>
    <div class="row tight" id="quickRow">
      <button data-act="std3">论文标准 3 传感器</button>
      <button data-act="k1">最优 k=1</button>
      <button data-act="k2">最优 k=2</button>
      <button data-act="k3">最优 k=3</button>
      <button data-act="all">全选 18 位</button>
      <button data-act="none">清空</button>
    </div>

    <label class="field">当前场景推荐（点击套用）</label>
    <div class="chips" id="recList" style="max-height:250px;overflow:auto"></div>

    <label class="field">18 个候选点位 <span style="text-transform:none;letter-spacing:0">· 徽章为 2cm/5cm 最坏 Δloss</span></label>
    <div class="chips" id="chipList"></div>
  </aside>

  <section class="panel">
    <h2>2D 人体可信度图 <span class="tag">产品 A+C</span></h2>
    <p class="sub">点击 SVG 上的圆点或下方点位可开关传感器；悬停/点击关节查看供信号设备与盲区。灰色虚线环为论文指标体系忽略的关节（共 7 个），评估 17 个。</p>
    <div class="stage-wrap">
      <div>
        <svg class="body" id="bodySvg" viewBox="60 24 1000 640" role="img"
             aria-label="人体正背面关节可信度与候选佩戴点"></svg>
        <div class="legend">
          <span><i style="background:var(--green)"></i>强实测支撑</span>
          <span><i style="background:var(--yellow)"></i>弱覆盖</span>
          <span><i style="background:var(--red)"></i>模型脑补盲区</span>
          <span><i style="background:var(--mute)"></i>未选/无信号</span>
          <span><i style="background:var(--accent)"></i>已选传感器</span>
        </div>
      </div>
      <div class="inspector" id="inspector"></div>
    </div>
  </section>
</div>

<div class="grid2">
  <section class="panel">
    <h2>逐关节覆盖与结构性盲区 <span class="tag">worst first</span></h2>
    <p class="sub">按当前选择的转移损失从高到低排序；“缺口”为该关节相对全身体素最优（密集佩戴理想值）的差额。</p>
    <div class="scroll"><table id="covTable"></table></div>
  </section>
  <section class="panel">
    <h2>D2 边际收益曲线 <span class="tag">k = 1..6</span></h2>
    <p class="sub" id="d2sub"></p>
    <svg class="chart" id="d2chart" viewBox="0 0 620 320" role="img"
         aria-label="设备数与最优平均转移损失曲线"></svg>
    <div class="legend"><span><i style="background:var(--accent)"></i>k 个设备的最优组合</span>
      <span><i style="background:#94a3b8"></i>论文标准 3 传感器基线</span>
      <span id="d2p1legend" style="display:none"><i style="background:var(--accent2)"></i>Phase 1 实测配置</span></div>
  </section>
</div>

<section class="panel" style="margin-top:16px">
  <h2>D1 位置容差 <span class="tag">2 cm / 5 cm</span></h2>
  <p class="sub">传感器在半径内漂移时，该点位的最坏 / 平均 Δloss（%）。绿色 = 抗漂移，红色 = 敏感；变暗的卡片为未选点位，点击卡片可开关。</p>
  <div class="gridD1" id="tolGrid"></div>
</section>

<section class="panel" style="margin-top:16px">
  <h2>Phase 1 · 真实 GAE 与边缘基准 <span class="tag" id="p1tag">待同步</span></h2>
  <div id="p1body"></div>
</section>

<p class="foot">
数据来源：官方 <span class="mono" id="metaLoss"></span>（24×6890 转移损失），SMPL 静息网格用于 2 cm / 5 cm 邻域。
可信度色带阈值：绿 &lt; <span id="thG"></span>，黄 &lt; <span id="thY"></span>，红 ≥ <span id="thY2"></span>（转移损失，越低越好）。
本页为离线预计算静态页，无任何网络请求。
</p>
</div>

<script id="payload" type="application/json">__PAYLOAD__</script>
<script>
(function(){
"use strict";
var D = JSON.parse(document.getElementById('payload').textContent);
var TH = D.meta.thresholds;
var IGN = {}; D.joints.ignored.forEach(function(j){ IGN[j] = 1; });
var GROUP_ORDER = ['standard','upper','lower','torso'];
var GROUP_LABEL = {standard:'论文标准位', upper:'上肢', lower:'下肢', torso:'躯干'};

var state = { dom:'right', preset:'all_day', sel:{}, joint:null };
D.candidates.right && Object.keys(D.candidates.right).forEach(function(n){
  state.sel[n] = (n === 'wrist' || n === 'pocket' || n === 'ear');
});
var CAND = function(){ return D.candidates[state.dom]; };
var TAB = function(){ return D.transfers[state.dom]; };
var TOL = function(){ return D.tolerance[state.dom] || {}; };

/* ---------- helpers ---------- */
function el(tag, attrs, kids){
  var e = document.createElementNS('http://www.w3.org/2000/svg', tag);
  for (var k in attrs) e.setAttribute(k, attrs[k]);
  (kids||[]).forEach(function(c){ e.appendChild(c); });
  return e;
}
function fmt(v, n){ return (v===null||v===undefined) ? '—' : Number(v).toFixed(n===undefined?4:n); }
function pct(v){ return (v===null||v===undefined) ? '—' : (v>=0?'+':'') + Number(v).toFixed(2) + '%'; }
function band(loss){
  if (loss === null || loss === undefined) return 'n';
  if (loss < TH.green) return 'g';
  if (loss < TH.yellow) return 'y';
  return 'r';
}
function bandName(b){ return b==='g'?'强实测支撑':b==='y'?'弱覆盖':b==='r'?'模型脑补盲区':'无信号'; }
var COLOR = {g:'#22c55e', y:'#eab308', r:'#ef4444', n:'#475569'};
function selectedNames(){
  return Object.keys(CAND()).filter(function(n){ return state.sel[n]; });
}
function lossesFor(names){
  var tab = TAB(), out = new Array(24);
  for (var j=0;j<24;j++){
    var best = Infinity, who = null;
    for (var i=0;i<names.length;i++){
      var v = tab[names[i]][j];
      if (v < best){ best = v; who = names[i]; }
    }
    out[j] = names.length ? {loss:best, by:who} : null;
  }
  return out;
}
function weightedScore(names){
  if (!names.length) return null;
  var w = D.presets[state.preset].weights, tab = TAB(), num = 0, den = 0;
  for (var j=0;j<24;j++){
    if (!w[j]) continue;
    var best = Infinity;
    for (var i=0;i<names.length;i++) best = Math.min(best, tab[names[i]][j]);
    num += w[j]*best; den += w[j];
  }
  return den ? num/den : null;
}
function jointLabel(j){ return 'j'+j+' '+D.joints.names[j]; }

/* ---------- layout of the two views ---------- */
var SCALE = 300, TOPY = 0.62, TOP = 46;
var VIEWS = [
  // SMPL puts the subject's left on +x; facing the viewer it lands on the
  // image right, which is the plain (unmirrored) projection for both views.
  {key:'front', label:'正面 Front', cx:300, mirror:false, front:true},
  {key:'back',  label:'背面 Back',  cx:820, mirror:false, front:false}
];
function proj(p, view){
  var x = view.mirror ? -p[0] : p[0];
  return [view.cx + x*SCALE, TOP + (TOPY - p[1])*SCALE];
}
function pinVisible(p, view){
  // > 0 faces the front camera; allow a little slack for near-flat surface
  return view.front ? p[2] > -0.005 : p[2] < 0.005;
}

/* SMPL rest pose is a T-pose. Arms are lowered for display only (a schematic
   A-pose reads better); loss data and pin identity are untouched. Rotation is
   about the shoulder, so the joint chain stays attached. */
var ARM_DROP = 1.22;             // radians down from the T-pose horizontal
var ARM_JOINTS = {16:1, 18:1, 20:1, 22:1, 17:1, 19:1, 21:1, 23:1};
function dropAbout(p, shoulder, sign){
  var a = sign * ARM_DROP, ca = Math.cos(a), sa = Math.sin(a);
  var dx = p[0]-shoulder[0], dy = p[1]-shoulder[1];
  return [shoulder[0] + dx*ca - dy*sa, shoulder[1] + dx*sa + dy*ca, p[2]];
}
function armShoulder(x){
  return D.joints.coords[x >= 0 ? 16 : 17];
}
function dispJoint(j){
  var co = D.joints.coords[j];
  if (!ARM_JOINTS[j]) return co;
  // World y points up, so a downward fold is a negative rotation on +x.
  return dropAbout(co, armShoulder(co[0]), co[0] >= 0 ? -1 : 1);
}
function dispPin(name, p){
  if (!(name === 'wrist' || /_upper$/.test(name))) return p;
  return dropAbout(p, armShoulder(p[0]), p[0] >= 0 ? -1 : 1);
}

/* ---------- body silhouette ---------- */
function seg(g, a, b, w){
  g.appendChild(el('line', {x1:a[0], y1:a[1], x2:b[0], y2:b[1], class:'sil',
    'stroke-width':w, 'stroke-linecap':'round'}));
}
function drawBody(g, view){
  var P = function(j){ return proj(dispJoint(j), view); };
  var pt = function(x, y){ var p = proj([x, y, 0], view); return p[0].toFixed(1)+','+p[1].toFixed(1); };

  // limbs first (behind torso)
  seg(g, P(1), P(4), 27); seg(g, P(4), P(7), 19); seg(g, P(7), P(10), 14);
  seg(g, P(2), P(5), 27); seg(g, P(5), P(8), 19); seg(g, P(8), P(11), 14);
  seg(g, P(16), P(18), 15); seg(g, P(18), P(20), 11); seg(g, P(20), P(22), 9);
  seg(g, P(17), P(19), 15); seg(g, P(19), P(21), 11); seg(g, P(21), P(23), 9);

  // torso: shoulder line -> armpit -> waist -> hip -> crotch, tapered
  var d = 'M' + pt(-0.185, 0.235) + ' Q' + pt(0, 0.255) + ' ' + pt(0.185, 0.235) +
    ' Q' + pt(0.205, 0.17) + ' ' + pt(0.168, 0.10) +
    ' Q' + pt(0.14, 0.02) + ' ' + pt(0.132, -0.06) +
    ' Q' + pt(0.118, -0.20) + ' ' + pt(0.102, -0.285) +
    ' Q' + pt(0.09, -0.34) + ' ' + pt(0, -0.335) +
    ' Q' + pt(-0.09, -0.34) + ' ' + pt(-0.102, -0.285) +
    ' Q' + pt(-0.118, -0.20) + ' ' + pt(-0.132, -0.06) +
    ' Q' + pt(-0.14, 0.02) + ' ' + pt(-0.168, 0.10) +
    ' Q' + pt(-0.205, 0.17) + ' ' + pt(-0.185, 0.235) + ' Z';
  g.appendChild(el('path', {d:d, class:'sil soft'}, []));

  // deltoids + neck + head
  var ls = P(16), rs = P(17);
  g.appendChild(el('circle', {cx:ls[0], cy:ls[1]+5, r:12, class:'sil'}, []));
  g.appendChild(el('circle', {cx:rs[0], cy:rs[1]+5, r:12, class:'sil'}, []));
  seg(g, P(12), P(15), 15);
  var hd = P(15);
  g.appendChild(el('ellipse', {cx:hd[0], cy:hd[1]-14, rx:20, ry:25, class:'sil'}, []));

  // hands and feet
  [[22,7],[23,7],[10,9],[11,9]].forEach(function(h){
    var p = P(h[0]);
    g.appendChild(el('ellipse', {cx:p[0], cy:p[1]+3, rx:h[1], ry:h[1]*0.62, class:'sil'}, []));
  });
}

/* ---------- render the body ---------- */
var svg = document.getElementById('bodySvg');
var svgJoints = [], svgPins = {};

function buildBody(){
  while (svg.firstChild) svg.removeChild(svg.firstChild);
  svgJoints = []; svgPins = {};
  var defs = el('defs', {}, []);
  ['g','y','r','n'].forEach(function(k){
    var f = el('filter', {id:'glow-'+k, x:'-60%', y:'-60%', width:'220%', height:'220%'}, []);
    var b = el('feGaussianBlur', {stdDeviation:'3.2', result:'b'}, []);
    var m = el('feMerge', {}, [el('feMergeNode',{in:'b'}), el('feMergeNode',{in:'SourceGraphic'})]);
    f.appendChild(b); f.appendChild(m); defs.appendChild(f);
  });
  svg.appendChild(defs);

  VIEWS.forEach(function(view){
    var g = el('g', {}, []);
    drawBody(g, view);
    var lbl = el('text', {x:view.cx, y:628, 'text-anchor':'middle', class:'view-lbl'});
    lbl.textContent = view.label;
    g.appendChild(lbl);
    var lbl2 = el('text', {x:view.cx, y:646, 'text-anchor':'middle', class:'view-lbl2'});
    lbl2.textContent = view.front ? 'z > 0 体表' : 'z < 0 体表';
    g.appendChild(lbl2);
    svg.appendChild(g);
  });

  // pins on the view whose surface they sit on: front for z>0, back for z<0.
  // A pin exactly on the side (|z| < 5 mm) is drawn on both.
  var names = Object.keys(CAND());
  VIEWS.forEach(function(view){
    var g = el('g', {class:'pins'}, []);
    names.forEach(function(n){
      var c = CAND()[n];
      if (!pinVisible(c.pos, view)) return;
      var p = proj(dispPin(n, c.pos), view);
      var grp = el('g', {class:'pin', 'data-name':n,
                         transform:'translate('+p[0].toFixed(1)+','+p[1].toFixed(1)+')'}, []);
      var body = el('circle', {r:7.5, class:'body'}, []);
      var hit = el('circle', {r:13, class:'hit'}, []);
      var tip = el('title', {}, []);
      tip.textContent = n + '  vertex ' + c.vid;
      grp.appendChild(hit); grp.appendChild(body); grp.appendChild(tip);
      var lab = el('text', {x:11, y:3.2, 'text-anchor':'start'}, []);
      lab.textContent = shortName(n);
      grp.appendChild(lab);
      grp.addEventListener('click', function(){ togglePin(n); });
      (svgPins[n] = svgPins[n] || []).push({body:body, label:lab});
      g.appendChild(grp);
    });
    svg.appendChild(g);
  });

  // joints on both views
  VIEWS.forEach(function(view){
    var g = el('g', {class:'joints'}, []);
    D.joints.coords.forEach(function(co, j){
      var p = proj(dispJoint(j), view);
      var ign = !!IGN[j];
      var grp = el('g', {class:'joint' + (ign?' ign':''), 'data-joint':j,
                         transform:'translate('+p[0].toFixed(1)+','+p[1].toFixed(1)+')'}, []);
      var ring = el('circle', {r:ign?9:10, class:'ring', stroke:'#64748b'}, []);
      var core = el('circle', {r:ign?4.5:6, class:'core'}, []);
      grp.appendChild(ring); grp.appendChild(core);
      var lab = el('text', {x:0, y:ign?20:18, 'text-anchor':'middle'}, []);
      lab.textContent = 'j'+j;
      grp.appendChild(lab);
      grp.addEventListener('mouseenter', function(){ showJoint(j); });
      grp.addEventListener('click', function(){ showJoint(j); });
      svgJoints.push({g:grp, core:core, ring:ring, joint:j, ign:ign});
      g.appendChild(grp);
    });
    svg.appendChild(g);
  });
}

function shortName(n){
  if (n === 'ear') return 'ear';
  if (n === 'pocket') return 'pkt';
  if (n === 'wrist') return 'wr';
  var m = /^a(\d)_(\w+)$/.exec(n);
  return m ? 'a' + m[1] + m[2][0] : n;
}

function togglePin(name){
  state.sel[name] = !state.sel[name];
  refresh();
}

/* ---------- control panel ---------- */
function buildControls(){
  var seg = document.getElementById('domSeg');
  seg.querySelectorAll('button').forEach(function(b){
    b.addEventListener('click', function(){
      state.dom = b.getAttribute('data-dom');
      // candidate names differ per hand only by vertex ids; selection carries over
      refresh();
    });
  });

  var sel = document.getElementById('presetSel');
  Object.keys(D.presets).forEach(function(key){
    var o = document.createElement('option');
    o.value = key; o.textContent = D.presets[key].label + ' (' + key + ')';
    sel.appendChild(o);
  });
  sel.value = state.preset;
  sel.addEventListener('change', function(){ state.preset = sel.value; refresh(); });

  document.getElementById('quickRow').querySelectorAll('button').forEach(function(b){
    b.addEventListener('click', function(){ quick(b.getAttribute('data-act')); });
  });
}

function bestNames(k){
  // preset-aware optimum first, then the unweighted D2 row as fallback
  var rec = D.preset_recs.filter(function(r){
    return r.preset === state.preset && r.dominant === state.dom &&
           r.k === k && r.rank === 1; })[0];
  if (rec) return rec.devices.split('+');
  var marg = D.marginal.filter(function(r){
    return r.dominant === state.dom && r.k === k; })[0];
  return marg ? marg.devices.split('+') : null;
}

function quick(act){
  var names = Object.keys(CAND());
  if (act === 'std3'){
    ['wrist','pocket','ear'].forEach(function(n){ state.sel[n] = true; });
  } else if (act === 'all'){
    names.forEach(function(n){ state.sel[n] = true; });
  } else if (act === 'none'){
    names.forEach(function(n){ state.sel[n] = false; });
  } else {
    var picked = bestNames(parseInt(act.slice(1), 10));
    if (!picked) return;
    names.forEach(function(n){ state.sel[n] = false; });
    picked.forEach(function(n){ if (n in state.sel) state.sel[n] = true; });
  }
  refresh();
}

function buildChips(){
  var box = document.getElementById('chipList');
  box.innerHTML = '';
  var cand = CAND(), tol = TOL(), seen = {};
  GROUP_ORDER.forEach(function(group){
    var names = Object.keys(cand).filter(function(n){ return cand[n].group === group; });
    if (!names.length) return;
    var head = document.createElement('div');
    head.className = 'grp';
    head.textContent = GROUP_LABEL[group] + ' · ' + names.length;
    box.appendChild(head);
    names.forEach(function(n){
      var c = cand[n], t = tol[n] || {}, r5 = t.r5 || null;
      var chip = document.createElement('div');
      chip.className = 'chip' + (state.sel[n] ? ' sel' : '');
      chip.setAttribute('data-name', n);
      var cls = 'n';
      if (r5) cls = r5.pct <= 5 ? 'g' : r5.pct >= 15 ? 'r' : 'y';
      chip.innerHTML =
        '<span class="dot"></span>' +
        '<span class="nm">' + n + '</span>' +
        '<span class="vtx">v' + c.vid + '</span>' +
        '<span class="tol ' + cls + '">2cm ' + (t.r2?pct(t.r2.pct):'—') +
        ' / 5cm ' + (r5?pct(r5.pct):'—') + '</span>';
      chip.addEventListener('click', function(){ togglePin(n); });
      box.appendChild(chip);
    });
  });
}

function buildRecList(){
  var box = document.getElementById('recList');
  box.innerHTML = '';
  var rows = D.preset_recs.filter(function(r){
    return r.preset === state.preset && r.dominant === state.dom;
  });
  if (!rows.length){ box.innerHTML = '<div class="grp">（无预计算）</div>'; return; }
  var byK = {};
  rows.forEach(function(r){ if (r.rank === 1) byK[r.k] = r; });
  Object.keys(byK).sort(function(a,b){ return a-b; }).forEach(function(k){
    var r = byK[k];
    var line = document.createElement('div');
    line.className = 'chip';
    line.innerHTML = '<span class="dot" style="background:#a78bfa;border-color:#a78bfa"></span>' +
      '<span class="nm">k=' + k + ' · ' + r.devices.replace(/\+/g, ' + ') + '</span>' +
      '<span class="vtx">' + fmt(r.weighted_loss, 4) + '</span>';
    line.addEventListener('click', function(){ quick('k' + k); });
    line.title = '按当前预设权重的最优 k=' + k + ' 组合';
    box.appendChild(line);
  });
}

/* ---------- credibility render ---------- */
function refresh(){
  var names = selectedNames();
  var res = lossesFor(names);
  var dom = state.dom;

  document.querySelectorAll('#domSeg button').forEach(function(b){
    b.classList.toggle('on', b.getAttribute('data-dom') === dom);
  });
  var desc = D.presets[state.preset];
  document.getElementById('presetDesc').textContent = desc.description +
    (desc.focus.length ? '（加权关节：' + desc.focus.map(function(j){return 'j'+j;}).join(' ') + '）'
                       : '（评估 17 关节等权）');

  // joints
  svgJoints.forEach(function(item){
    var r = res[item.joint];
    var b = r ? band(r.loss) : 'n';
    item.core.setAttribute('fill', COLOR[b]);
    item.core.setAttribute('stroke', b==='n' ? '#0b1220' : '#0b1220');
    item.g.style.filter = (b==='n'||item.ign) ? 'none' : 'url(#glow-'+b+')';
    item.ring.setAttribute('stroke', item.ign ? '#64748b' : 'rgba(255,255,255,.18)');
  });

  // pins
  Object.keys(svgPins).forEach(function(n){
    svgPins[n].forEach(function(p){
      var on = !!state.sel[n];
      p.body.setAttribute('fill', on ? '#0e7490' : 'rgba(10,16,26,.72)');
      p.body.setAttribute('stroke', on ? '#38bdf8' : '#5b7290');
      p.body.setAttribute('r', on ? 8.5 : 6.5);
      // label only the active pins so the crowded torso stays readable
      p.label.style.display = on ? '' : 'none';
    });
  });

  // chips
  document.querySelectorAll('#chipList .chip').forEach(function(c){
    c.classList.toggle('sel', !!state.sel[c.getAttribute('data-name')]);
  });
  buildRecList();

  var score = weightedScore(names);
  renderInspector(names, res, score);
  renderCoverage(names, res);
  renderTolerance(names);
  renderD2(names, score);
  renderPhase1();
  renderMeta(names, res, score);
}

function renderMeta(names, res, score){
  var box = document.getElementById('metaRow');
  var std = D.standard3[state.dom];
  var parts = [
    '主导手：<b>' + (state.dom === 'right' ? '右' : '左') + '</b>',
    '已选：<b>' + names.length + '</b> / 18',
    '场景：<b>' + D.presets[state.preset].label + '</b>',
    '预设加权均值：<b>' + fmt(score, 4) + '</b>',
    '论文标准 3 传感器：<b>' + fmt(std.loss, 4) + '</b>'
  ];
  box.innerHTML = parts.map(function(p){ return '<span>' + p + '</span>'; }).join('');
  document.getElementById('metaLoss').textContent = D.meta.loss_map;
  document.getElementById('thG').textContent = TH.green.toFixed(2);
  document.getElementById('thY').textContent = TH.yellow.toFixed(2);
  document.getElementById('thY2').textContent = TH.yellow.toFixed(2);
}

/* ---------- inspector ---------- */
function showJoint(j){
  state.joint = j;
  var names = selectedNames();
  renderInspector(names, lossesFor(names), weightedScore(names));
}

function renderInspector(names, res, score){
  var box = document.getElementById('inspector');
  var j = state.joint;
  var head = '<div style="color:#64748b;font-size:11px;letter-spacing:.6px">关节检查器</div>';
  if (j === null || j === undefined){
    box.innerHTML = head +
      '<div class="big" style="color:#64748b">点击或悬停任意关节</div>' +
      '<div class="sub2">24 个 SMPL 关节，评估 17 个（忽略 ' +
      D.joints.ignored.map(function(x){return 'j'+x;}).join(', ') + '）</div>' +
      kv('已选传感器', names.length + ' 个') +
      kv('预设加权均值', fmt(score, 4)) +
      kv('全 18 位密集均值', fmt(denseMean(), 4));
    return;
  }
  var r = res[j];
  var ign = !!IGN[j];
  var loss = r ? r.loss : null;
  var b = band(loss);
  var floor = D.floor[j];
  var gap = loss === null ? null : loss - floor;
  var blind = loss !== null && loss >= TH.yellow;
  var html = head +
    '<div class="big">' + jointLabel(j) + '</div>' +
    '<div class="sub2">' + (ign ? '论文指标体系忽略（不参与评估）' : '参与评估的 17 关节之一') + '</div>' +
    kv('当前供信号设备', r ? r.by : '无') +
    kv('转移损失', fmt(loss)) +
    kv('相对全身最优缺口', gap === null ? '—' : '+'+fmt(gap)) +
    kv('密集 18 位可达', fmt(D.dense[state.dom][j])) +
    kv('全身体素最优', fmt(floor)) +
    kv('盲区判定', blind ? '是（下游模型需脑补）' : '否');
  html += '<span class="badge ' + b + '">' + bandName(b) +
          (ign ? ' · 已忽略' : '') + '</span>';
  if (!names.length){
    html += '<div class="mini" style="color:#fca5a5">未选择任何传感器：全部关节无实测支撑。</div>';
  }
  box.innerHTML = html;
}
function denseMean(){
  var a = D.dense[state.dom], s = 0, n = 0;
  D.joints.coords.forEach(function(_, j){ if (!IGN[j]){ s += a[j]; n++; } });
  return n ? s/n : null;
}
function kv(k, v){
  return '<div class="kv"><span class="k">' + k + '</span><span class="v">' + v + '</span></div>';
}

/* ---------- coverage table ---------- */
function renderCoverage(names, res){
  var head = '<thead><tr><th>关节</th><th>状态</th><th>供信号</th>' +
             '<th class="num">损失</th><th class="num">缺口</th></tr></thead>';
  var order = res.map(function(r, j){ return {j:j, r:r}; }).sort(function(a, b){
    var la = a.r ? a.r.loss : -1, lb = b.r ? b.r.loss : -1;
    if (la !== lb) return lb - la;
    return a.j - b.j;
  });
  var body = '<tbody>' + order.map(function(o){
    var j = o.j, r = o.r, b = r ? band(r.loss) : 'n';
    var gap = r ? r.loss - D.floor[j] : null;
    return '<tr class="' + (IGN[j] ? 'ign' : '') + '">' +
      '<td>' + jointLabel(j) + (IGN[j] ? ' <span style="font-size:10px">·忽略</span>' : '') + '</td>' +
      '<td><span style="color:' + COLOR[b] + '">●</span> ' + bandName(b) + '</td>' +
      '<td class="mono">' + (r ? r.by : '—') + '</td>' +
      '<td class="num">' + fmt(r ? r.loss : null) + '</td>' +
      '<td class="num">' + (gap === null ? '—' : '+'+fmt(gap)) + '</td></tr>';
  }).join('') + '</tbody>';
  document.getElementById('covTable').innerHTML = head + body;
}

/* ---------- D1 tolerance cards ---------- */
function renderTolerance(names){
  var box = document.getElementById('tolGrid');
  var tol = TOL(), cand = CAND();
  box.innerHTML = '';
  Object.keys(cand).forEach(function(n){
    var t = tol[n]; if (!t) return;
    var on = !!state.sel[n];
    var r2 = t.r2 || {pct:null, nb:0}, r5 = t.r5 || {pct:null, nb:0};
    var cls = function(v){ return v===null||v===undefined ? 'n' : v<=5 ? 'g' : v>=15 ? 'r' : 'y'; };
    var card = document.createElement('div');
    card.className = 'tcard' + (on ? ' sel' : ' dim');
    card.innerHTML =
      '<div class="hd"><span class="nm">' + n + '</span>' +
      '<span class="bl">v' + t.vid + '</span></div>' +
      '<div class="metrics">' +
        '<div class="m"><b>' + fmt(t.base, 4) + '</b><span>基线</span></div>' +
        '<div class="m ' + cls(r2.pct) + '"><b>' + (r2.pct===null?'—':pct(r2.pct)) + '</b><span>2cm</span></div>' +
        '<div class="m ' + cls(r5.pct) + '"><b>' + (r5.pct===null?'—':pct(r5.pct)) + '</b><span>5cm</span></div>' +
      '</div>' +
      '<div class="ft">邻域顶点 ' + r2.nb + ' / ' + r5.nb +
      ' · 影响最大 j' + (r5.worst===undefined?'—':r5.worst) + '</div>';
    card.addEventListener('click', function(){ togglePin(n); });
    box.appendChild(card);
  });
  if (!Object.keys(cand).some(function(n){ return !!state.sel[n]; }))
    box.insertAdjacentHTML('beforeend',
      '<div class="mini" style="grid-column:1/-1;color:#fca5a5">未选择设备；卡片变暗。</div>');
}

/* ---------- D2 chart ---------- */
function renderD2(names, score){
  var svg2 = document.getElementById('d2chart');
  while (svg2.firstChild) svg2.removeChild(svg2.firstChild);
  var rows = D.marginal.filter(function(r){ return r.dominant === state.dom; })
                        .sort(function(a,b){ return a.k-b.k; });
  var W = 620, H = 320, L = 58, R = 78, T = 30, B = 44;
  var ks = rows.map(function(r){ return r.k; });
  var vals = rows.map(function(r){ return r.mean_loss; });
  var std = D.standard3[state.dom].loss;
  var p1 = (D.phase1 && D.phase1.overall || []).filter(function(r){
    return r.mean_loss !== null && r.mean_loss !== undefined; });
  var useP1 = p1.length >= 2;
  var all = vals.concat(useP1 ? p1.map(function(r){return r.mean_loss;}) : []).concat([std]);
  var lo = Math.min.apply(null, all), hi = Math.max.apply(null, all);
  var pad = (hi - lo) * 0.18 || 0.01; lo -= pad; hi += pad;
  var x = function(k){ return L + (k - 1) / 5 * (W - L - R); };
  var y = function(v){ return T + (hi - v) / (hi - lo) * (H - T - B); };

  // grid + y ticks
  for (var t=0;t<=4;t++){
    var v = lo + (hi-lo)*t/4, yy = y(v);
    svg2.appendChild(el('line', {x1:L, y1:yy, x2:W-R, y2:yy, class:'grid'}, []));
    var tx = el('text', {x:L-8, y:yy+3.5, 'text-anchor':'end', class:'tick'}, []);
    tx.textContent = v.toFixed(3);
    svg2.appendChild(tx);
  }
  // x ticks
  ks.forEach(function(k){
    var tx = el('text', {x:x(k), y:H-B+18, 'text-anchor':'middle', class:'tick'}, []);
    tx.textContent = 'k=' + k;
    svg2.appendChild(tx);
  });
  svg2.appendChild(el('line', {x1:L, y1:H-B, x2:W-R, y2:H-B, class:'axis'}, []));
  svg2.appendChild(el('line', {x1:L, y1:T, x2:L, y2:H-B, class:'axis'}, []));

  // standard-3 reference, labelled at the right so the descending curve and its
  // per-step gain annotations stay clear
  svg2.appendChild(el('line', {x1:L, y1:y(std), x2:W-R, y2:y(std), class:'std'}, []));
  var sl = el('text', {x:W-R-4, y:y(std)-6, 'text-anchor':'end', class:'lbl'}, []);
  sl.textContent = '论文标准 3 传感器 ' + std.toFixed(4);
  svg2.appendChild(sl);

  // optimal curve; gain annotations sit above the earlier points and below the
  // last one so they never collide with the descending line
  var dpath = rows.map(function(r, i){ return (i?'L':'M') + x(r.k).toFixed(1) + ',' + y(r.mean_loss).toFixed(1); }).join(' ');
  svg2.appendChild(el('path', {d:dpath, class:'series'}, []));
  rows.forEach(function(r){
    svg2.appendChild(el('circle', {cx:x(r.k), cy:y(r.mean_loss), r:4.2, class:'pt'}, []));
    if (r.next_delta_loss !== null && r.next_delta_loss !== undefined){
      var a = el('text', {x:x(r.k), y:y(r.mean_loss)-11, 'text-anchor':'middle', class:'ann'}, []);
      a.textContent = '−' + r.next_delta_loss.toFixed(4);
      svg2.appendChild(a);
    }
    var vl = el('text', {x:x(r.k), y:y(r.mean_loss)+16, 'text-anchor':'middle', class:'tick'}, []);
    vl.textContent = r.mean_loss.toFixed(4);
    svg2.appendChild(vl);
  });

  if (useP1){
    var pv = p1.map(function(r){ return r.mean_loss; });
    var path2 = p1.map(function(r, i){
      return (i?'L':'M') + x(r.k).toFixed(1) + ',' + y(r.mean_loss).toFixed(1); }).join(' ');
    svg2.appendChild(el('path', {d:path2, class:'series2'}, []));
    p1.forEach(function(r){
      svg2.appendChild(el('circle', {cx:x(r.k), cy:y(r.mean_loss), r:3.4, class:'pt2'}, []));
    });
    // right axis for GAE if present
    var gaes = p1.map(function(r){ return r.gae; }).filter(function(v){ return v !== null && v !== undefined; });
    if (gaes.length >= 2){
      var glo = Math.min.apply(null, gaes), ghi = Math.max.apply(null, gaes);
      var ry = function(v){ return H-B - (v-glo)/((ghi-glo)||1) * (H-T-B); };
      p1.forEach(function(r){
        if (r.gae === null || r.gae === undefined) return;
        svg2.appendChild(el('circle', {cx:x(r.k), cy:ry(r.gae), r:2.6, class:'pt2'}, []));
      });
      var gl = el('text', {x:W-R+6, y:ry(glo), class:'tick'}, []);
      gl.textContent = glo.toFixed(3); svg2.appendChild(gl);
      var gh = el('text', {x:W-R+6, y:ry(ghi)+3, class:'tick'}, []);
      gh.textContent = ghi.toFixed(3); svg2.appendChild(gh);
      var ax = el('text', {x:W-R+6, y:T-6, class:'tick'}, []);
      ax.textContent = 'GAE→'; svg2.appendChild(ax);
    }
  }

  var yl = el('text', {x:L, y:14, class:'lbl'}, []);
  yl.textContent = '最优平均转移损失（越低越好）';
  svg2.appendChild(yl);
  document.getElementById('d2p1legend').style.display = useP1 ? '' : 'none';

  document.getElementById('d2sub').textContent =
    '当前选择 ' + names.length + ' 个（预设加权均值 ' + fmt(score, 4) + '）；曲线为各 k 的精确最优组合，标注为多买一个设备的收益。' +
    (useP1 ? '紫色虚线为 Phase 1 真实 GAE 消融中实测配置的转移损失，可对照排序是否成立。' : '');
}

/* ---------- Phase 1 panel ---------- */
function tableHTML(cols, rows, numCols){
  var head = '<thead><tr>' + cols.map(function(c, i){
    return '<th class="' + (numCols && numCols.indexOf(i)>=0 ? 'num':'') + '">'+c+'</th>';
  }).join('') + '</tr></thead>';
  var body = '<tbody>' + rows.map(function(r){
    return '<tr>' + r.map(function(c, i){
      var isNum = numCols && numCols.indexOf(i) >= 0;
      return '<td class="' + (isNum?'num':'') + '">' + c + '</td>';
    }).join('') + '</tr>';
  }).join('') + '</tbody>';
  return '<table>' + head + body + '</table>';
}
function renderPhase1(){
  var box = document.getElementById('p1body');
  var tag = document.getElementById('p1tag');
  var p = D.phase1;
  if (!p || !p.available){
    tag.textContent = '待同步';
    box.innerHTML =
      '<div class="notice"><b>' + D.pending + '</b>' +
      'Phase 1 需在远端 GPU 机器生成 <span class="mono">phase1_summary.json</span>' +
      '（官方 HPE 复现 + 消融 + CPU/GPU 延迟），拷回 ' +
      '<span class="mono">imuplace/out/phase1/</span> 后重新导出本页，即自动嵌入：' +
      '<br><code>python -m imuplace.cli export-html</code>' +
      '<div class="mini">在此之前不展示任何估算数字，避免把代理量当作实测 GAE。</div></div>';
    return;
  }
  tag.textContent = p.source || '已嵌入';
  var html = '';
  if (p.official_hpe && p.official_hpe.mean_GAE_by_focus){
    var g = p.official_hpe.mean_GAE_by_focus;
    var rows = Object.keys(g).map(function(k){ return [k, fmt(g[k], 4)]; });
    html += '<div style="font-size:12px;color:#93a4bd;margin-bottom:6px">官方 HPE 复现 · 平均 GAE（按 focus）</div>' +
            tableHTML(['focus','mean GAE'], rows, [1]);
  }
  var abl = (p.ablation && p.ablation.table) || [];
  if (abl.length){
    var pick = abl.filter(function(r){
      var tag = String(r.tags || '');
      return tag.indexOf('imuplace_rec') >= 0 || tag.indexOf('paper_standard') >= 0;
    });
    if (pick.length){
      var rows2 = pick.slice(0, 14).map(function(r){
        return [r.focus, r.k, r.devices, fmt(r.mean_loss, 4), fmt(r.GlobalAngularError, 3)];
      });
      html += '<div style="font-size:12px;color:#93a4bd;margin:12px 0 6px">imuplace 推荐位 vs 论文标准 · 真实 GAE</div>' +
              tableHTML(['focus','k','devices','transfer loss','real GAE'], rows2, [1,3,4]);
    }
    var corr = p.ablation.correlations || {};
    var crows = Object.keys(corr).filter(function(k){ return corr[k] && corr[k].pearson_loss_vs_GAE !== undefined; })
      .map(function(k){ return [k, corr[k].n, fmt(corr[k].pearson_loss_vs_GAE,3), fmt(corr[k].spearman_loss_vs_GAE,3)]; });
    if (crows.length){
      html += '<div style="font-size:12px;color:#93a4bd;margin:12px 0 6px">代理排序与真实 GAE 的相关性</div>' +
              tableHTML(['scope','n','Pearson','Spearman'], crows, [1,2,3]);
    }
  }
  var bench = (p.benchmark && p.benchmark.table) || [];
  if (bench.length){
    var parsed = bench.map(function(r){
      return {device:r.device, k:+r.k, seq:+r.seq_len,
              ms:+r.latency_ms_per_seq_mean, fps:+r.effective_fps, vram:+r.peak_vram_mb};
    }).filter(function(r){ return isFinite(r.ms); });
    var maxMs = Math.max.apply(null, parsed.map(function(r){ return r.ms; })) || 1;
    html += '<div style="font-size:12px;color:#93a4bd;margin:12px 0 4px">边缘推理延迟（每序列）</div><div class="bars">';
    parsed.forEach(function(r){
      var isGpu = r.device === 'cuda';
      html += '<div class="bar"><span class="nm">' + r.device + ' k=' + r.k + ' T=' + r.seq + '</span>' +
        '<span class="track"><span class="fill" style="width:' + (100*r.ms/maxMs).toFixed(1) +
        '%;background:' + (isGpu ? '#22c55e' : '#38bdf8') + '"></span></span>' +
        '<span class="val">' + r.ms.toFixed(1) + ' ms · ' + r.fps.toFixed(0) + ' FPS</span></div>';
    });
    html += '</div>';
    var brows = parsed.map(function(r){
      return [r.device, 'k='+r.k, 'T='+r.seq, r.ms.toFixed(2), r.fps.toFixed(1),
              isFinite(r.vram) ? r.vram.toFixed(0) : '—'];
    });
    html += '<div style="margin-top:8px">' + tableHTML(['device','k','T','ms/seq','FPS','VRAM MB'], brows, [3,4,5]) + '</div>';
  }
  if (!html){
    html = '<div class="notice">Phase 1 已嵌入，但没有可展示的表格字段。</div>';
  }
  var meta = [];
  if (p.generated_at) meta.push('生成于 ' + p.generated_at);
  if (p.gpu) meta.push(p.gpu);
  if (p.torch) meta.push('torch ' + p.torch);
  if (meta.length) html = '<div class="mini" style="margin:0 0 8px">' + meta.join(' · ') + '</div>' + html;
  box.innerHTML = html;
}

/* ---------- boot ---------- */
buildControls();
buildChips();
buildBody();
refresh();
// Fit the viewBox to the drawn content so the two figures fill the panel
// regardless of SCALE / pin labels changing.
(function fit(){
  var b = svg.getBBox(), pad = 18;
  svg.setAttribute('viewBox', [b.x-pad, b.y-pad, b.width+2*pad, b.height+2*pad]
    .map(function(v){ return v.toFixed(0); }).join(' '));
})();
})();
</script>
</body>
</html>
'''
