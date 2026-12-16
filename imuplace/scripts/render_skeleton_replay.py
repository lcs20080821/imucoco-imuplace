"""Phase-3: 2D multi-view skeleton comparison replay for real IMUCoCo clips.

For 1-2 real test-set clips, run the official IMUCoCo + Poser(DTP) checkpoints
under four instrumentation conditions:

    1. 1-IMU (wrist)
    2. 3-IMU Standard (wrist + pocket + ear)
    3. 3-IMU imuplace (region-specific, e.g. wrist + pocket + a2_torso)
    4. 8-IMU Dense (all eight watch IMUs)

Each condition is scored with the official Global Angular Error (GAE, degrees)
computed on ``EVAL_JOINTS`` exactly as ``utils/evalautor.HPEEvaluator`` does,
then rendered as a two-row, four-column 2D animation:

    top row    front view  (X vs Y)
    bottom row side view   (Z vs Y)

The ground-truth skeleton is drawn faint gray dashed behind each colored
prediction.  A GIF is always written; an MP4 is written too when ``ffmpeg`` is
on PATH.  ``replay_metrics.json`` records the exact numbers.

This module intentionally avoids aitviewer / PyQt5 / pyvista / OpenGL.

Usage
-----
    # full run on the GPU server (default clips: Squats, Golf Swing)
    python imuplace/scripts/render_skeleton_replay.py

    # explicit clips / smaller window + 3D replay export
    python imuplace/scripts/render_skeleton_replay.py \
        --clips Squats "Golf Swing" --max-frames 240 --stride 3 --device cuda \
        --export-3d-json out/phase3/replay_3d.json

    # lightweight CPU check with synthetic poses (no dataset/checkpoints)
    python imuplace/scripts/render_skeleton_replay.py --self-test
"""

from __future__ import annotations

import argparse
import glob
import json
import math
import os
import shutil
import sys
import tempfile
from datetime import datetime

# Windows conda envs link both torch's and MKL-numpy's libiomp5md.dll.
# shortcut: only silences the duplicate-runtime guard; revisit if a crash
# appears in a NumPy-heavy path.
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, FFMpegWriter, PillowWriter

# ---------------------------------------------------------------------------
# Paths.  Production inference needs cwd == the vendor repo (path_config's
# dataset / checkpoint paths are relative); the script chdir's there only in
# ``run`` so ``--self-test`` stays independent.
# ---------------------------------------------------------------------------
THIS_DIR = os.path.dirname(os.path.abspath(__file__))
IMUPLACE_DIR = os.path.dirname(THIS_DIR)              # .../imuplace
VENDOR_DIR = os.path.join(IMUPLACE_DIR, "vendor", "IMUCoCo")

for _p in (VENDOR_DIR, IMUPLACE_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import torch

try:
    from articulate.math.angular import angle_between, radian_to_degree
except ModuleNotFoundError:
    def angle_between(rot1: torch.Tensor, rot2: torch.Tensor) -> torch.Tensor:
        """SO(3) geodesic angle in radians when vendor articulate is absent."""
        offsets = rot1.reshape(-1, 3, 3).transpose(1, 2).bmm(rot2.reshape(-1, 3, 3))
        trace = offsets[:, 0, 0] + offsets[:, 1, 1] + offsets[:, 2, 2]
        return torch.acos(torch.clamp((trace - 1.0) * 0.5, -1.0, 1.0))

    def radian_to_degree(q):
        return q * (180.0 / math.pi)
from imuplace import vids

# ---------------------------------------------------------------------------
# Constants (mirror evaluate_imucoco_hpe.py / run_phase1_eval.py)
# ---------------------------------------------------------------------------
PARSED_DIR = os.path.join(VENDOR_DIR, "datasets", "parsed",
                          "IMUCoCo_real_imu_position_only")
PARTICIPANT_CSV = os.path.join(VENDOR_DIR, "datasets", "raw", "IMUCoCo",
                               "participant_info.csv")
SMPL_PATH = os.path.join(VENDOR_DIR, "smpl", "SMPL_MALE.pkl")

# IMU ordering inside each .pt file: [wrist, pocket, ear, a1, a2, a3, a4, a5]
DEVICE_INDEX = {"wrist": 0, "pocket": 1, "ear": 2,
                "a1": 3, "a2": 4, "a3": 5, "a4": 6, "a5": 7}
STANDARD_3 = ("wrist", "pocket", "ear")
ALL_8 = STANDARD_3 + tuple(f"a{i}" for i in range(1, 6))

# imuplace's recommended third sensor per recording focus.
PLACEMENT_3 = {
    "torso": ("wrist", "pocket", "a2_torso"),
    "upper": ("pocket", "ear", "a4_upper"),
    "lower": ("wrist", "ear", "a4_lower"),
}

TEST_PIDS = ("P10", "P11", "P12")
# Focus each demo activity is most informative in (falls back to first match).
CLIP_FOCUS_PREF = {"squats": "torso", "golf swing": "upper"}

DEFAULT_CLIPS = ("Squats", "Golf Swing")
DEFAULT_MAX_FRAMES = 240
DEFAULT_STRIDE = 3
SOURCE_FPS = 60.0
EVAL_JOINTS = vids.EVAL_JOINTS

COLORS = ("#1f77b4", "#ff7f0e", "#2ca02c", "#d62728")
GT_COLOR = "#9a9a9a"


# ---------------------------------------------------------------------------
# Filename / participant helpers
# ---------------------------------------------------------------------------
def _parse_clip_name(path):
    """'IMUCoCo_P10_Torso_Squats.pt' -> ('P10', 'torso', 'Squats')."""
    parts = os.path.basename(path).split("_")
    pid = parts[1] if len(parts) >= 2 else ""
    focus = parts[2].lower() if len(parts) >= 3 else "upper"
    activity = "_".join(parts[3:])
    if activity.endswith(".pt"):
        activity = activity[:-3]
    return pid, focus, activity


def _load_dominant_hands():
    hands = {}
    if os.path.exists(PARTICIPANT_CSV):
        import csv
        with open(PARTICIPANT_CSV, newline="") as f:
            for row in csv.DictReader(f):
                hands[row["participant_id"]] = row["dominant_hand"].lower()
    return hands


def select_clip_files(specs, parsed_dir=PARSED_DIR):
    """Resolve user specs (filenames or substrings) to one .pt file each.

    Preference: participant in the P10-P12 test split, then the focus that
    shows the activity best (Torso for Squats, Upper for Golf Swing).  Ties are
    broken lexicographically so runs are deterministic.  A spec that matches
    nothing is skipped with a warning.
    """
    files = sorted(glob.glob(os.path.join(parsed_dir, "*.pt")))
    if not files:
        return []
    chosen, used = [], set()
    for spec in specs:
        needle = os.path.basename(spec).lower()
        cands = [f for f in files
                 if needle in os.path.basename(f).lower() and f not in used]
        if not cands:
            print(f"[clips] no .pt matches {spec!r} in {parsed_dir}")
            continue

        def score(path):
            pid, focus, activity = _parse_clip_name(path)
            s = 10 if pid in TEST_PIDS else 0
            if CLIP_FOCUS_PREF.get(activity.lower()) == focus:
                s += 5
            return s

        best = sorted(cands, key=lambda f: (-score(f), os.path.basename(f)))[0]
        chosen.append(best)
        used.add(best)
        pid, focus, activity = _parse_clip_name(best)
        print(f"[clips] {spec!r} -> {os.path.basename(best)} "
              f"({pid}, {focus} focus)")
    return chosen


# ---------------------------------------------------------------------------
# High-kinematic-energy window
# ---------------------------------------------------------------------------
def pick_energy_window(joints, window):
    """Return (start, end) of the length-``window`` slice with most motion.

    ``joints`` is (T, 24, 3) and may be numpy or a CPU torch tensor.  Motion is
    the summed per-frame displacement of the evaluated joints.
    """
    if torch.is_tensor(joints):
        joints = joints.detach().cpu().numpy()
    joints = np.asarray(joints, dtype=np.float64)
    T = joints.shape[0]
    if T <= window:
        return 0, T

    vel = np.linalg.norm(np.diff(joints[:, EVAL_JOINTS], axis=0),
                         axis=-1).sum(axis=1)          # (T-1,)
    energy = np.concatenate(([0.0], vel))              # (T,)
    csum = np.concatenate(([0.0], np.cumsum(energy)))
    window_sums = csum[window:] - csum[:-window]       # (T-window+1,)
    start = int(np.argmax(window_sums))
    return start, start + window


# ---------------------------------------------------------------------------
# GAE + root alignment
# ---------------------------------------------------------------------------
def gae_from_global(pred_global, gt_global):
    """Per-frame, per-joint GAE in degrees.  Both inputs (N, 24, 3, 3)."""
    n = pred_global.shape[0]
    angles = angle_between(pred_global.reshape(-1, 3, 3),
                           gt_global.reshape(-1, 3, 3))
    return radian_to_degree(angles).view(n, 24)


def align_and_score(pred_global, gt_local, model):
    """Align the predicted root to GT, then return (gae, pred joints, gt joints).

    Follows ``utils/evalautor.HPEEvaluator``: overwrite the predicted root
    global rotation with the GT one, inverse-kinematics to local rotations,
    forward-kinematics to joint positions, and translate so joint 0 matches.
    """
    T = pred_global.shape[0]
    gt_global, gt_joints = model.forward_kinematics(
        gt_local.reshape(-1, 24, 3, 3), calc_mesh=False)
    gt_global = gt_global.view(T, 24, 3, 3)
    gt_joints = gt_joints.view(T, 24, 3)

    pred = pred_global.clone()
    pred[:, 0] = gt_global[:, 0]
    gae = gae_from_global(pred, gt_global)          # (T, 24)

    pred_local = model.inverse_kinematics_R(
        pred.reshape(-1, 24, 3, 3)).view(-1, 24, 3, 3)
    _, pred_joints = model.forward_kinematics(pred_local, calc_mesh=False)
    pred_joints = pred_joints.view(T, 24, 3)
    pred_joints = pred_joints + (gt_joints[:, 0:1] - pred_joints[:, 0:1])
    return gae, pred_joints, gt_joints


# ---------------------------------------------------------------------------
# Model / weights
# ---------------------------------------------------------------------------
def resolve_device(name):
    if name == "cpu":
        return torch.device("cpu")
    if name == "cuda":
        return torch.device("cuda:0")
    return torch.device("cuda:0" if torch.cuda.is_available() else "cpu")


def load_models(device):
    """Load IMUCoCo, Poser(DTP) and a ParametricModel on ``device``."""
    os.chdir(VENDOR_DIR)   # path_config + imu_config use relative paths
    from articulate.model import ParametricModel
    from models.dtp import Poser
    from models.imucoco import IMUCoCo
    from utils import imu_config
    import path_config

    vc_cat = torch.tensor(imu_config.vertex_coordinates_with_category).float().to(device)
    jc_cat = torch.tensor(imu_config.joint_coordinates_with_category).float().to(device)
    coordinate_max = torch.max(vc_cat[:, 1:], dim=0).values
    coordinate_min = torch.min(vc_cat[:, 1:], dim=0).values

    imucoco = IMUCoCo(
        coordinate_origins=jc_cat,
        coordinate_max=coordinate_max,
        coordinate_min=coordinate_min,
        smpl_mesh_coordinates=vc_cat,
        n_hidden=128, n_kr_hidden=32,
        n_mfe_layers=2, n_jnm_layers=3, n_sce_freq=4, n_sce_emb=40,
        online_mode=False,
        joint_node_allocation_map=path_config.saved_imucoco_loss_map_path,
        joint_node_max_err_tolerance=-1,
    ).to(device)
    imucoco.load_state_dict(
        torch.load(path_config.saved_imucoco_checkpoint_path, map_location=device),
        strict=False)
    imucoco.freeze()
    imucoco.eval()

    poser = Poser(joint_feature_dim=128, n_hidden=300, n_glb=40, num_layer=3,
                  n_total_devices=24, load_tran_module=True).to(device)
    poser.load_state_dict(
        torch.load(path_config.saved_hpe_checkpoint_path, map_location=device),
        strict=False)
    poser.eval()

    model = ParametricModel(SMPL_PATH, device=device)
    vertex_coordinates = torch.tensor(imu_config.vertex_coordinates).float().to(device)
    return imucoco, poser, model, vertex_coordinates


# ---------------------------------------------------------------------------
# Clip loading / window prep
# ---------------------------------------------------------------------------
def load_clip(path):
    """Load the fields needed for replay directly from a parsed .pt file."""
    data = torch.load(path, map_location="cpu")
    orientation = data["joint"]["orientation"].float()          # (T,24,3,3)
    glb_r6d = orientation[:, :, :, :2].transpose(2, 3).flatten(2).clone()
    return {
        "pose_local": data["gt"]["pose_local"].float(),          # (T,24,3,3)
        "imu": data["imu"]["imu"].float(),                       # (T,8,9)
        "glb_r6d": glb_r6d,                                      # (T,24,6)
        "velocity": data["joint"]["asp_velocity"].float(),       # (T,24,3)
    }


def _device_indices(names):
    return [DEVICE_INDEX[n.split("_", 1)[0] if n.startswith("a") else n]
            for n in names]


def _vertex_ids(names, focus, vid_table):
    """Bare a1..a5 in ALL_8 resolve to the clip's focus region."""
    return [vid_table[n] if n in vid_table else vid_table[f"{n}_{focus}"]
            for n in names]


def conditions_for_focus(focus):
    """(metrics label, panel label, device names) for the four conditions."""
    placement = PLACEMENT_3.get(focus, STANDARD_3)
    return [
        ("1-IMU (wrist)", "1-IMU (wrist)", ("wrist",)),
        ("3-IMU Standard (wrist+pocket+ear)",
         "3-IMU Standard\n(wrist+pocket+ear)",
         STANDARD_3),
        (f"3-IMU imuplace ({'+'.join(placement)})",
         f"3-IMU imuplace\n({'+'.join(placement)})",
         placement),
        ("8-IMU Dense (all 8)", "8-IMU Dense (all 8)", ALL_8),
    ]


# ---------------------------------------------------------------------------
# Inference
# ---------------------------------------------------------------------------
@torch.no_grad()
def predict_window(imucoco, poser, vertex_coordinates, imu_window,
                   device_indices, vertex_ids, v_init, glb_init, device):
    """Predict global joint rotations (T,24,3,3) for one placement on a window."""
    idx = torch.as_tensor(device_indices, dtype=torch.long, device=device)
    b_imu = imu_window.to(device)[None][:, :, idx, :]        # (1,T,k,9)
    coords = vertex_coordinates[torch.as_tensor(vertex_ids, device=device)]
    imucoco.set_current_device_coordinates(coords)
    imucoco.buffer_placement_codes_with_current_devices(parallel=False)
    feats = imucoco.inference_time_forward_mesh(b_imu)
    glb, _, _ = poser.forward(x=feats, v_init=v_init, glb_init=glb_init,
                              seq_len=[b_imu.shape[1]], compute_tran="transpose")
    return glb[0]


# ---------------------------------------------------------------------------
# Rendering
# ---------------------------------------------------------------------------
def parent_edges(parent):
    """[(parent_j, j)] for every non-root joint."""
    return [(p, j) for j, p in enumerate(parent) if p is not None]


def _skeleton_path(points, edges):
    """Line path with NaN separators so one Line2D draws the whole skeleton."""
    xs, ys = [], []
    for a, b in edges:
        xs.extend((points[a, 0], points[b, 0], np.nan))
        ys.extend((points[a, 1], points[b, 1], np.nan))
    return np.asarray(xs), np.asarray(ys)


def _robust_limits(frames):
    """Consistent axis limits shared by every panel of one view."""
    flat = np.concatenate(frames, axis=0).reshape(-1, 3)
    lo = np.percentile(flat, 1, axis=0)
    hi = np.percentile(flat, 99, axis=0)
    span = np.maximum(hi - lo, 0.5)
    center = (lo + hi) / 2.0
    half = span / 2.0 * 1.15
    return center - half, center + half


def render_comparison(gif_path, mp4_path, gt_frames, pred_frames, panel_labels,
                      per_frame_gae, edges, fps, suptitle, dpi=100):
    """Write the 2x4 front/side animation.

    gt_frames        (F,24,3) numpy
    pred_frames      list of (F,24,3) numpy, one per condition
    panel_labels     list of short multi-line titles, one per condition
    per_frame_gae    list of (N,) mean-GAE-over-EVAL_JOINTS per condition,
                     one value per source frame; titles show the mean
    """
    gt_frames = np.asarray(gt_frames, dtype=np.float64)
    pred_frames = [np.asarray(p, dtype=np.float64) for p in pred_frames]
    F = gt_frames.shape[0]
    n = len(pred_frames)

    lo, hi = _robust_limits([gt_frames] + pred_frames)
    xlim, ylim, zlim = (lo[0], hi[0]), (lo[1], hi[1]), (lo[2], hi[2])
    if np.diff(zlim) < 0.3:      # nearly planar clip: keep a usable side view
        zc = float(np.mean(zlim))
        zlim = (zc - 0.15, zc + 0.15)

    fig, axes = plt.subplots(2, n, figsize=(4 * n, 8), dpi=dpi, squeeze=False)
    fig.suptitle(suptitle, fontsize=12)
    time_text = fig.text(0.5, 0.015, "", ha="center", fontsize=10)

    lines = []          # (front/side) -> [(gt_line, pred_line)] per column
    for col in range(n):
        mean_gae = float(np.mean(per_frame_gae[col]))
        for row in range(2):
            ax = axes[row, col]
            ax.grid(alpha=0.2)
            ax.set_aspect("equal", adjustable="box")
            if row == 0:
                ax.set_xlim(xlim)
                ax.set_ylim(ylim)
                ax.set_xlabel("X (m)")
                ax.set_title(f"{panel_labels[col]}\nGAE {mean_gae:.1f}°",
                             fontsize=9)
            else:
                ax.set_xlim(zlim)
                ax.set_ylim(ylim)
                ax.set_xlabel("Z (m)")
                ax.set_title(f"Side view · GAE {mean_gae:.1f}°", fontsize=9)
            ax.set_ylabel("Y (m)")
            gt_line, = ax.plot([], [], color=GT_COLOR, ls="--", lw=1.3,
                               alpha=0.55, zorder=1)
            pred_line, = ax.plot([], [], color=COLORS[col % len(COLORS)],
                                 lw=2.2, solid_capstyle="round", zorder=2)
            lines.append((gt_line, pred_line))

    fig.tight_layout(rect=(0, 0.03, 1, 0.94))

    def _paths(points, side):
        pts = points[:, (2, 1)] if side else points[:, (0, 1)]
        return _skeleton_path(pts, edges)

    def update(i):
        for col in range(n):
            for row in range(2):
                gt_line, pred_line = lines[col * 2 + row]
                gx, gy = _paths(gt_frames[i], side=row == 1)
                px, py = _paths(pred_frames[col][i], side=row == 1)
                gt_line.set_data(gx, gy)
                pred_line.set_data(px, py)
        time_text.set_text(f"frame {i + 1}/{F}    t = {i / fps:.2f} s")
        return ()

    def _new_anim():
        return FuncAnimation(fig, update, frames=F, interval=1000.0 / fps,
                             blit=False)

    written = {"gif": gif_path, "mp4": None}
    anim = _new_anim()
    anim.save(gif_path, writer=PillowWriter(fps=fps))
    print(f"[render] wrote {gif_path}")

    if mp4_path:
        try:
            anim2 = _new_anim()
            anim2.save(mp4_path, writer=FFMpegWriter(fps=fps, bitrate=2400))
            written["mp4"] = mp4_path
            print(f"[render] wrote {mp4_path}")
        except Exception as exc:                      # ffmpeg missing/broken
            print(f"[render] MP4 skipped ({exc}); GIF is still available")

    plt.close(fig)
    return written


# ---------------------------------------------------------------------------
# Synthetic self-test (CPU only, no dataset / checkpoints / SMPL)
# ---------------------------------------------------------------------------
SMPL_PARENT = [None, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 9, 9,
               12, 13, 14, 16, 17, 18, 19, 20, 21]

# Approximate T-pose joints (meters) used only by the synthetic self-test.
_REST = np.array([
    [0.00, 0.95, 0.00], [0.09, 0.90, 0.00], [-0.09, 0.90, 0.00],
    [0.00, 1.05, 0.00], [0.10, 0.52, 0.00], [-0.10, 0.52, 0.00],
    [0.00, 1.18, 0.00], [0.11, 0.10, 0.00], [-0.11, 0.10, 0.00],
    [0.00, 1.30, 0.00], [0.11, 0.02, 0.10], [-0.11, 0.02, 0.10],
    [0.00, 1.40, 0.00], [0.18, 1.38, 0.00], [-0.18, 1.38, 0.00],
    [0.00, 1.55, 0.00], [0.42, 1.38, 0.00], [-0.42, 1.38, 0.00],
    [0.60, 1.20, 0.00], [-0.60, 1.20, 0.00], [0.72, 1.05, 0.00],
    [-0.72, 1.05, 0.00], [0.15, 0.02, 0.15], [-0.15, 0.02, 0.15],
])
_REST_OFFSETS = np.zeros_like(_REST)
for _j in range(1, 24):
    _REST_OFFSETS[_j] = _REST[_j] - _REST[SMPL_PARENT[_j]]


def _rot(axis, angles):
    """Rodrigues rotation matrices about one axis for a batch of angles."""
    c, s = np.cos(angles), np.sin(angles)
    R = np.zeros((len(angles), 3, 3))
    if axis == 0:
        R[:, 0, 0] = 1
        R[:, 1, 1], R[:, 1, 2] = c, -s
        R[:, 2, 1], R[:, 2, 2] = s, c
    elif axis == 1:
        R[:, 1, 1] = 1
        R[:, 0, 0], R[:, 0, 2] = c, s
        R[:, 2, 0], R[:, 2, 2] = -s, c
    else:
        R[:, 2, 2] = 1
        R[:, 0, 0], R[:, 0, 1] = c, -s
        R[:, 1, 0], R[:, 1, 1] = s, c
    return R


def _global_from_local(local):
    G = np.empty_like(local)
    G[:, 0] = local[:, 0]
    for j in range(1, 24):
        G[:, j] = np.einsum("tij,tjk->tik", G[:, SMPL_PARENT[j]], local[:, j])
    return G


def _positions_from_global(global_rot, root_pos):
    T = global_rot.shape[0]
    pos = np.empty((T, 24, 3))
    pos[:, 0] = root_pos
    for j in range(1, 24):
        p = SMPL_PARENT[j]
        pos[:, j] = pos[:, p] + np.einsum("tij,j->ti",
                                          global_rot[:, p], _REST_OFFSETS[j])
    return pos


def _synthetic_sequence(n_frames):
    """A jogging-like GT motion and four increasingly wrong predictions."""
    t = np.arange(n_frames, dtype=np.float64)
    phase = 2.0 * math.pi * t / max(n_frames - 1, 1)

    local = np.tile(np.eye(3), (n_frames, 24, 1, 1))
    axes = {1: 0, 2: 0, 4: 0, 5: 0, 16: 0, 17: 0, 18: 0, 19: 0,
            3: 1, 6: 1, 9: 1, 12: 1, 13: 2, 14: 2, 20: 2, 21: 2}
    for j, axis in axes.items():
        amp = math.radians(18.0 if j in (4, 5, 18, 19) else 9.0)
        local[:, j] = _rot(axis, amp * np.sin(phase + 0.35 * j))

    glob = _global_from_local(local)
    root = np.zeros((n_frames, 3))
    root[:, 1] = 0.95 + 0.03 * np.sin(2 * phase)
    gt_joints = _positions_from_global(glob, root)

    preds_r, preds_j = [], []
    for c in range(4):
        err = math.radians(10.0 + 8.0 * c)       # 10 / 18 / 26 / 34 deg
        ang = err * np.sin(phase[:, None] + 0.8 * np.arange(24)[None, :])
        delta = _rot(0, ang.reshape(-1)).reshape(n_frames, 24, 3, 3)
        pg = np.einsum("tjik,tjkl->tjil", glob, delta)
        preds_r.append(pg)
        preds_j.append(_positions_from_global(pg, root))
    return (torch.from_numpy(glob).float(), torch.from_numpy(gt_joints).float(),
            [torch.from_numpy(p).float() for p in preds_r],
            [torch.from_numpy(p).float() for p in preds_j])


def run_self_test(n_frames=10, export_path=None):
    """End-to-end CPU smoke test: kinematics -> GAE -> layout -> GIF.

    Returns a dict with the artifact path and the checks that passed.  Raises
    AssertionError on failure.  ``export_path`` (a path, or ``True`` for the
    self-test temp dir) also writes a synthetic ``replay_3d.json``.
    """
    # 1) GAE must recover an exact known angle.
    ident = torch.eye(3).repeat(n_frames, 24, 1, 1)
    turned = _rot(2, np.full(n_frames, math.radians(10.0)))
    pred = torch.from_numpy(np.tile(turned[:, None], (1, 24, 1, 1))).float()
    gae = gae_from_global(pred, ident)          # degrees
    assert torch.allclose(gae[:, EVAL_JOINTS],
                          torch.full_like(gae[:, EVAL_JOINTS], 10.0),
                          atol=1e-3), "GAE is not the expected 10 degrees"

    # 2) The energy window must land on the moving burst.
    joints = np.zeros((40, 24, 3))
    joints[20:31, 4, 0] = np.linspace(0.0, 0.5, 11)   # joint 4 is evaluated
    joints[31:, 4, 0] = 0.5
    start, end = pick_energy_window(joints, window=10)
    assert start in (20, 21) and end == start + 10, (start, end)

    # 3) Render the synthetic motion and read the GIF back.
    gt_rot, gt_joints, pred_rots, pred_joints = _synthetic_sequence(n_frames)
    gaes = [gae_from_global(p, gt_rot)[:, EVAL_JOINTS] for p in pred_rots]
    per_frame_gae = [g.mean(1).numpy() for g in gaes]
    labels = ["1-IMU (wrist)", "3-IMU Standard", "3-IMU imuplace", "8-IMU Dense"]

    out_dir = tempfile.mkdtemp(prefix="imuplace_phase3_selftest_")
    gif_path = os.path.join(out_dir, "self_test_comparison.gif")
    written = render_comparison(
        gif_path, None,
        gt_joints.numpy(), [p.numpy() for p in pred_joints],
        labels, per_frame_gae, parent_edges(SMPL_PARENT),
        fps=10.0, suptitle=f"Phase-3 self-test ({n_frames} synthetic frames)")

    from PIL import Image
    assert os.path.getsize(gif_path) > 1000, "GIF looks empty"
    with Image.open(gif_path) as im:
        frames = im.n_frames
    assert frames == n_frames, f"GIF has {frames} frames, expected {n_frames}"

    if export_path is True:
        export_path = os.path.join(out_dir, "replay_3d.json")
    if export_path:
        _write_replay_3d(export_path, [{
            "file": "self_test_synthetic",
            "activity": "Self Test",
            "participant": "SYN",
            "focus": "torso",
            "dominant": "right",
            "fps": 10.0,
            "frames": n_frames,
            "window": [start, end],
            "gt_joints": _q4(gt_joints.numpy()),
            "conditions": [{
                "name": label,
                "devices": [],
                "mean_gae_deg": round(float(g.mean()), 4),
                "max_gae_deg": round(float(g.max()), 4),
                "frame_gae_deg": _q4(per_frame_gae[c]),
                "per_joint_gae_deg": {str(j): round(float(g[:, i].mean()), 4)
                                      for i, j in enumerate(EVAL_JOINTS)},
                "joints": _q4(pred_joints[c].numpy()),
            } for c, (label, g) in enumerate(zip(labels, gaes))],
        }])

    summary = {
        "gif": written["gif"],
        "frames": frames,
        "mean_gae_deg": [float(np.mean(g)) for g in per_frame_gae],
        "window": [start, end],
        "replay_3d": export_path,
    }
    print("[self-test] PASS")
    print(f"  gif: {summary['gif']} ({frames} frames)")
    print(f"  mean GAE per condition: "
          f"{['%.1f' % v for v in summary['mean_gae_deg']]} deg")
    if export_path:
        print(f"  replay_3d: {export_path}")
    return summary


# ---------------------------------------------------------------------------
# Full run
# ---------------------------------------------------------------------------
def _jsonable(obj):
    if isinstance(obj, dict):
        return {str(k): _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, (np.floating, np.integer)):
        return obj.item()
    if torch.is_tensor(obj):
        return obj.detach().cpu().tolist()
    return obj


def _q4(arr):
    """Quantize to 4 decimals (compact replay JSON)."""
    return np.round(np.asarray(arr, dtype=np.float64), 4).tolist()


def _write_replay_3d(path, clips):
    payload = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "source_fps": SOURCE_FPS,
        "clips": clips,
    }
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(_jsonable(payload), f, separators=(",", ":"),
                  ensure_ascii=False)
    print(f"[main] wrote {path}")


def process_clip(path, args, device, models):
    imucoco, poser, model, vertex_coordinates = models
    pid, focus, activity = _parse_clip_name(path)
    dominant = _load_dominant_hands().get(pid, "right")
    vid_table = vids.candidates(dominant)

    clip = load_clip(path)
    T = clip["pose_local"].shape[0]
    start, end = pick_energy_window(
        model.forward_kinematics(clip["pose_local"].reshape(-1, 24, 3, 3),
                                 calc_mesh=False)[1].view(T, 24, 3),
        min(args.max_frames, T))
    window = end - start
    print(f"[clip] {os.path.basename(path)}: {T} frames, "
          f"window [{start},{end}) ({window} @ {SOURCE_FPS:.0f} Hz), "
          f"{dominant}-dominant {focus}")

    imu_w = clip["imu"][start:end]
    gt_local_w = clip["pose_local"][start:end].to(device)

    vel = clip["velocity"][start].clone()
    vel[1:] = vel[1:] - vel[0]
    v_init = vel[None].to(device)
    glb_init = clip["glb_r6d"][start][None].to(device)

    conditions = conditions_for_focus(focus)
    pred_frames, gae_frames, metrics = [], [], []
    for label, panel_label, names in conditions:
        pred_global = predict_window(
            imucoco, poser, vertex_coordinates, imu_w,
            _device_indices(names), _vertex_ids(names, focus, vid_table),
            v_init, glb_init, device)
        gae, pred_joints, gt_joints = align_and_score(pred_global, gt_local_w, model)
        gae = gae[:, EVAL_JOINTS]

        pred_frames.append(pred_joints.detach().cpu().numpy())
        gae_frames.append(gae.mean(1).detach().cpu().numpy())

        gae_cpu = gae.detach().cpu().numpy()
        metrics.append({
            "name": label,
            "devices": list(names),
            "mean_gae_deg": float(gae_cpu.mean()),
            "max_gae_deg": float(gae_cpu.max()),
            "per_joint_gae_deg": {str(j): float(gae_cpu[:, i].mean())
                                  for i, j in enumerate(EVAL_JOINTS)},
        })
        print(f"  [cond] {label:<44s} GAE {gae_cpu.mean():6.2f}°")

    # Subsample for animation: 60 Hz / stride -> GIF fps.
    stride = max(1, args.stride)
    idx = np.arange(0, window, stride)
    gt_np = gt_joints.detach().cpu().numpy()[idx]
    pred_np = [p[idx] for p in pred_frames]
    fps = SOURCE_FPS / stride

    slug = os.path.splitext(os.path.basename(path))[0].lower().replace(" ", "_")
    gif_path = os.path.join(args.out_dir, f"{slug}_comparison.gif")
    mp4_path = (os.path.join(args.out_dir, f"{slug}_comparison.mp4")
                if shutil.which("ffmpeg") else None)
    # Titles report the exact full-window GAE, not just the subsampled frames.
    written = render_comparison(
        gif_path, mp4_path, gt_np, pred_np,
        [c[1] for c in conditions], gae_frames,
        parent_edges(model.parent), fps=fps,
        suptitle=(f"{activity} · {pid} · {focus} focus · "
                  f"frames {start}-{end} @ {SOURCE_FPS:.0f} Hz"))

    # FK returns root-centred joints (``J - J[0]``); adding J[0] back puts the
    # replay in the raw SMPL frame shared by ``v_template`` / ``joints.coords``,
    # so the exported mesh draws around the skeleton with no transform.
    origin = model._J[0].detach().cpu().numpy()
    replay_3d = {
        "file": os.path.basename(path),
        "activity": activity,
        "participant": pid,
        "focus": focus,
        "dominant": dominant,
        "fps": round(float(fps), 4),
        "frames": int(len(idx)),
        "window": [int(start), int(end)],
        "gt_joints": _q4(gt_np + origin),
        "conditions": [{
            "name": label,
            "devices": list(names),
            "mean_gae_deg": round(float(m["mean_gae_deg"]), 4),
            "max_gae_deg": round(float(m["max_gae_deg"]), 4),
            "frame_gae_deg": _q4(np.asarray(gae_f)[idx]),
            "per_joint_gae_deg": {k: round(float(v), 4)
                                  for k, v in m["per_joint_gae_deg"].items()},
            "joints": _q4(joints_f + origin),
        } for (label, _, names), m, gae_f, joints_f
            in zip(conditions, metrics, gae_frames, pred_np)],
    }

    return {
        "file": os.path.basename(path),
        "activity": activity,
        "participant": pid,
        "focus": focus,
        "dominant": dominant,
        "total_frames": int(T),
        "window": [int(start), int(end)],
        "source_fps": SOURCE_FPS,
        "stride": stride,
        "rendered_frames": int(len(idx)),
        "gif_fps": fps,
        "scope": "window",
        "conditions": metrics,
        "artifacts": written,
    }, replay_3d


def run(args):
    if args.max_frames < 2:
        raise SystemExit("--max-frames must be at least 2")
    if args.stride < 1:
        raise SystemExit("--stride must be at least 1")

    files = select_clip_files(args.clips)
    if not files:
        raise SystemExit(f"no clips matched {args.clips!r} in {PARSED_DIR}")

    # Resolve before load_models() chdir's into the vendor repo.
    args.out_dir = os.path.abspath(args.out_dir)
    if args.export_3d_json is True:
        args.export_3d_json = os.path.join(args.out_dir, "replay_3d.json")
    elif args.export_3d_json:
        args.export_3d_json = os.path.abspath(args.export_3d_json)
    device = resolve_device(args.device)
    print(f"[main] torch {torch.__version__}, device={device}")
    models = load_models(device)
    os.makedirs(args.out_dir, exist_ok=True)

    clips, clips_3d = [], []
    for path in files:
        metrics, replay_3d = process_clip(path, args, device, models)
        clips.append(metrics)
        clips_3d.append(replay_3d)

    payload = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "torch": torch.__version__,
        "device": str(device),
        "eval_joints": list(EVAL_JOINTS),
        "source_fps": SOURCE_FPS,
        "stride": args.stride,
        "max_frames": args.max_frames,
        "clips": clips,
    }
    out_json = os.path.join(args.out_dir, "replay_metrics.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(_jsonable(payload), f, indent=2, ensure_ascii=False)
    print(f"[main] wrote {out_json}")

    if args.export_3d_json:
        _write_replay_3d(args.export_3d_json, clips_3d)


def build_parser():
    parser = argparse.ArgumentParser(
        description="Phase-3 2D multi-view skeleton comparison replay")
    parser.add_argument("--clips", nargs="+", default=list(DEFAULT_CLIPS),
                        help=".pt filenames or substrings "
                             "(default: Squats 'Golf Swing')")
    parser.add_argument("--max-frames", type=int, default=DEFAULT_MAX_FRAMES,
                        help="length of the high-energy source window")
    parser.add_argument("--stride", type=int, default=DEFAULT_STRIDE,
                        help="source-frame subsampling for the animation")
    parser.add_argument("--out-dir",
                        default=os.path.join(IMUPLACE_DIR, "out", "phase3"))
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"],
                        default="auto")
    parser.add_argument("--export-3d-json", nargs="?", const=True, default=None,
                        metavar="PATH",
                        help="write quantized 3D joint replay JSON "
                             "(default: <out-dir>/replay_3d.json)")
    parser.add_argument("--self-test", action="store_true",
                        help="10-frame synthetic CPU render check (no data)")
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    if args.self_test:
        run_self_test(export_path=args.export_3d_json)
        return 0
    run(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
