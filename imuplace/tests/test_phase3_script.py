"""Assert-based checks for the Phase-3 replay script.

Run: python imuplace/tests/test_phase3_script.py   (also collectable by pytest)

Only CPU work is done here: a 10-frame synthetic render, a known-angle GAE
check, the energy-window picker and clip selection.  No dataset, checkpoint,
SMPL model or GPU is touched.
"""

import importlib.util
import json
import math
import os
import sys
import tempfile

import numpy as np

IMUPLACE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCRIPT_PATH = os.path.join(IMUPLACE_DIR, "scripts", "render_skeleton_replay.py")

if IMUPLACE_DIR not in sys.path:
    sys.path.insert(0, IMUPLACE_DIR)


def _load_module():
    spec = importlib.util.spec_from_file_location("render_skeleton_replay",
                                                  SCRIPT_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


mod = _load_module()


def test_gae_recovers_known_angle():
    """GAE of a pure 10-degree perturbation is exactly 10 degrees."""
    import torch
    n = 10
    ident = torch.eye(3).repeat(n, 24, 1, 1)
    turned = mod._rot(2, np.full(n, math.radians(10.0)))
    pred = torch.from_numpy(np.tile(turned[:, None], (1, 24, 1, 1))).float()
    gae = mod.gae_from_global(pred, ident)      # degrees
    assert gae.shape == (n, 24), gae.shape
    assert torch.allclose(gae[:, mod.EVAL_JOINTS],
                          torch.full_like(gae[:, mod.EVAL_JOINTS], 10.0),
                          atol=1e-3)


def test_energy_window_picks_burst():
    joints = np.zeros((40, 24, 3))
    joints[20:31, 4, 0] = np.linspace(0.0, 0.5, 11)   # joint 4 is evaluated
    joints[31:, 4, 0] = 0.5
    start, end = mod.pick_energy_window(joints, window=10)
    assert start in (20, 21), start
    assert end == start + 10


def test_energy_window_short_sequence():
    joints = np.zeros((5, 24, 3))
    assert mod.pick_energy_window(joints, window=10) == (0, 5)


def test_clip_selection_prefers_test_split_and_focus():
    tmp = tempfile.mkdtemp(prefix="imuplace_clips_")
    names = [
        "IMUCoCo_P01_Torso_Squats.pt",
        "IMUCoCo_P01_Upper_Golf Swing.pt",
        "IMUCoCo_P10_Torso_Squats.pt",
        "IMUCoCo_P10_Upper_Golf Swing.pt",
        "IMUCoCo_P12_Lower_Walking.pt",
    ]
    for name in names:
        open(os.path.join(tmp, name), "w").close()

    chosen = mod.select_clip_files(["Squats", "Golf Swing", "Walking"], tmp)
    picked = [os.path.basename(p) for p in chosen]
    assert picked == [
        "IMUCoCo_P10_Torso_Squats.pt",
        "IMUCoCo_P10_Upper_Golf Swing.pt",
        "IMUCoCo_P12_Lower_Walking.pt",
    ], picked

    # A spec that matches nothing is skipped, not fatal.
    assert mod.select_clip_files(["No Such Activity"], tmp) == []


def test_self_test_renders_gif():
    summary = mod.run_self_test(n_frames=10)
    assert os.path.exists(summary["gif"])
    assert os.path.getsize(summary["gif"]) > 1000
    assert summary["frames"] == 10
    assert len(summary["mean_gae_deg"]) == 4
    # Predictions get progressively worse, as constructed.
    gaes = summary["mean_gae_deg"]
    assert gaes == sorted(gaes)


def test_export_3d_json_self_test():
    """--self-test also writes a well-shaped synthetic replay_3d.json."""
    tmp = tempfile.mkdtemp(prefix="imuplace_replay3d_")
    path = os.path.join(tmp, "replay_3d.json")
    summary = mod.run_self_test(n_frames=10, export_path=path)
    assert summary["replay_3d"] == path
    assert os.path.getsize(path) > 500

    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    clip = data["clips"][0]
    assert clip["frames"] == 10
    assert len(clip["gt_joints"]) == 10
    assert len(clip["gt_joints"][0]) == 24
    assert all(len(p) == 3 for p in clip["gt_joints"][0])
    assert len(clip["conditions"]) == 4
    for cond in clip["conditions"]:
        assert len(cond["joints"]) == 10, cond["name"]
        assert len(cond["joints"][0]) == 24, cond["name"]
        assert len(cond["frame_gae_deg"]) == 10, cond["name"]
        assert len(cond["per_joint_gae_deg"]) == len(mod.EVAL_JOINTS)
        assert cond["mean_gae_deg"] >= 0 and cond["max_gae_deg"] >= 0


def main():
    tests = [
        test_gae_recovers_known_angle,
        test_energy_window_picks_burst,
        test_energy_window_short_sequence,
        test_clip_selection_prefers_test_split_and_focus,
        test_self_test_renders_gif,
        test_export_3d_json_self_test,
    ]
    for test in tests:
        test()
        print(f"PASS {test.__name__}")
    print(f"{len(tests)}/{len(tests)} passed")


if __name__ == "__main__":
    main()
