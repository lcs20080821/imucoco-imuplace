"""Phase-1 evaluation for the IMUCoCo reproduction.

Runs three things, all against the official checkpoint in
``imuplace/vendor/IMUCoCo``:

1. ablation   -- device-count ablation ``k = 1, 2, 3, 6, 8`` on the real IMUCoCo
   test set, plus explicit imuplace-recommended vs paper-standard placements,
   with real GAE / MPJPE / Jitter and the loss-map ``mean_loss`` for each case.
2. benchmark  -- IMUCoCo + Poser(DTP) inference latency / FPS / peak VRAM on CPU
   and CUDA (RTX 3060) for the same device counts.
3. summary    -- merge the official ``evaluate_imucoco_hpe.py`` results CSV (if
   present) into ``phase1_summary.json``.

The script only reads the vendor repo; it never modifies it. Outputs land in
``imuplace/out/phase1/``.

Usage
-----
    python imuplace/scripts/run_phase1_eval.py --mode all
    python imuplace/scripts/run_phase1_eval.py --mode ablation --limit-files 2
    python imuplace/scripts/run_phase1_eval.py --mode benchmark --bench-ts 60,300
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
import os
import sys
import time
from datetime import datetime

# ---------------------------------------------------------------------------
# Paths: run with cwd inside the vendor repo so ``path_config``'s relative
# dataset/checkpoint paths resolve, and add the imuplace package for the loss map.
# ---------------------------------------------------------------------------
THIS_DIR = os.path.dirname(os.path.abspath(__file__))
IMUPLACE_DIR = os.path.dirname(THIS_DIR)              # .../imuplace
WORKSPACE_DIR = os.path.dirname(IMUPLACE_DIR)         # .../topic_04_...
VENDOR_DIR = os.path.join(IMUPLACE_DIR, "vendor", "IMUCoCo")

# The vendor modules (models/ utils/ articulate/ path_config) must be importable,
# and so must the imuplace package for its already-validated loss-map helpers.
for _p in (VENDOR_DIR, IMUPLACE_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)
os.chdir(VENDOR_DIR)

import numpy as np
import pandas as pd
import torch

from models.dtp import Poser
from models.imucoco import IMUCoCo
from utils import imu_config
from utils.dataloader_hpe import get_hpe_dataloader
from utils.evalautor import HPEEvaluator, compute_mean_results_by_placement
import path_config

from imuplace import lossmap, vids as ip_vids

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
SEED = 1000
DEVICE_INDEX = {"wrist": 0, "pocket": 1, "ear": 2,
                "a1": 3, "a2": 4, "a3": 5, "a4": 6, "a5": 7}
FOCUS_CONFIGS = {
    "Upper": {"region": "upper"},
    "Lower": {"region": "lower"},
    "Torso": {"region": "torso"},
}
ABLATION_KS = (1, 2, 3, 6, 8)

GAE_KEY = "GlobalAngularError"
MPJPE_KEY = "JointPositionError"

LOSS_MAP_PATH = os.path.join(VENDOR_DIR, "saved_checkpoints", "all_error_loss_map.pth")


def _set_seed():
    import random
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)


def _base_device_name(full_name: str) -> str:
    """'a2_torso' -> 'a2'; 'wrist' -> 'wrist'."""
    return full_name.split("_", 1)[0] if full_name.startswith("a") else full_name


def _canonical_order(names):
    std = ["wrist", "pocket", "ear"]
    ordered = [n for n in std if n in names]
    ordered += sorted(n for n in names if n not in std)
    return tuple(ordered)


# ---------------------------------------------------------------------------
# Model / data construction (mirrors evaluate_imucoco_hpe.test_imucoco)
# ---------------------------------------------------------------------------
def build_models(device):
    vertex_coordinates_with_category = torch.tensor(
        imu_config.vertex_coordinates_with_category).float().to(device)
    joint_coordinates_with_category = torch.tensor(
        imu_config.joint_coordinates_with_category).float().to(device)
    coordinate_max = torch.max(vertex_coordinates_with_category[:, 1:], dim=0).values
    coordinate_min = torch.min(vertex_coordinates_with_category[:, 1:], dim=0).values

    imucoco = IMUCoCo(
        coordinate_origins=joint_coordinates_with_category,
        coordinate_max=coordinate_max,
        coordinate_min=coordinate_min,
        smpl_mesh_coordinates=vertex_coordinates_with_category,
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
    return imucoco, poser


def build_dataloader(device):
    return get_hpe_dataloader(
        dataset_path=path_config.parsed_pose_dataset_dir,
        datasets=["IMUCoCo_real_imu_position_only"],
        device=device, batch_size=1,
        parse_vjoints=True, parse_imu=True,
        parse_local_pose=True, parse_global_pose=True,
        parse_joint_vel=True, parse_joint_pos=True,
        parse_tran=True, parse_contact=False,
        parse_vinit=True, parse_pinit=False,
        use_joint_asp=True, joint_attr_to_root_position=True,
        use_kinematic_energy_sampling=False,
        val_split=0, is_test_set=True,
        local_pose_r6d=False, global_pose_r6d=True,
    )


# ---------------------------------------------------------------------------
# Case construction
# ---------------------------------------------------------------------------
def _best_subset(region, k, available, table):
    """Pick the k devices with lowest loss-map mean over the eval joints."""
    best_names, best_score = None, float("inf")
    for combo in itertools.combinations(sorted(available), k):
        score = lossmap.score(table, [combo_name_vid(n) for n in combo])
        if score < best_score:
            best_score, best_names = score, combo
    return best_names


def combo_name_vid(name):
    # right-dominant table is the canonical loss-map index for placement search
    return ip_vids.RIGHT_DOMINANT[name]


def build_cases(region):
    """Return {case_key: {devices, tags}} for one instrumentation focus."""
    available = ["wrist", "pocket", "ear"] + [f"a{i}_{region}" for i in range(1, 6)]
    table = lossmap.load(LOSS_MAP_PATH)

    cases = {}

    def add(devices, tag):
        devices = _canonical_order(devices)
        key = (region, devices)
        if key not in cases:
            cases[key] = {"devices": devices, "tags": set()}
        cases[key]["tags"].add(tag)

    # 1) device-count ablation using the loss-map-optimal subset available per k
    for k in ABLATION_KS:
        subset = _best_subset(region, k, available, table)
        add(subset, f"ablation_k{k}")

    # 2) paper-standard placements
    add(["wrist"], "paper_standard")
    add(["wrist", "pocket"], "paper_standard")
    add(["wrist", "pocket", "ear"], "paper_standard")

    # 3) imuplace-recommended placements, where the 8-watch recording has the sensors
    if region == "torso":
        add(["a2_torso"], "imuplace_rec")
        add(["pocket", "a2_torso"], "imuplace_rec")
        add(["wrist", "pocket", "a2_torso"], "imuplace_rec")
    elif region == "upper":
        add(["pocket", "ear", "a4_upper"], "imuplace_rec")
    elif region == "lower":
        for i in range(1, 6):
            add(["wrist", "ear", f"a{i}_lower"], "imuplace_rec")

    return cases


# ---------------------------------------------------------------------------
# Ablation
# ---------------------------------------------------------------------------
@torch.no_grad()
def run_ablation(args, device):
    _set_seed()
    print(f"[ablation] device={device}")
    imucoco, poser = build_models(device)
    evaluator = HPEEvaluator("smpl/SMPL_MALE.pkl", device=device, fps=60)
    vertex_coordinates = torch.tensor(imu_config.vertex_coordinates).float().to(device)
    table_np = lossmap.load(LOSS_MAP_PATH)

    dataloader = build_dataloader(device)
    print(f"[ablation] test files: {len(dataloader.dataset.samples)}")

    cases_by_focus = {focus: build_cases(cfg["region"])
                      for focus, cfg in FOCUS_CONFIGS.items()}
    results = {focus: {key: [] for key in cases_by_focus[focus]}
               for focus in FOCUS_CONFIGS}
    loss_by_case = {focus: {key: [] for key in cases_by_focus[focus]}
                    for focus in FOCUS_CONFIGS}
    n_seen = {focus: 0 for focus in FOCUS_CONFIGS}
    focus_i = {focus: 0 for focus in FOCUS_CONFIGS}

    t_start = time.time()
    for batch_idx, batch_data in enumerate(dataloader):
        focus_region = batch_data.get("imucoco_focus", [None])[0]
        if focus_region is None:
            continue
        focus = focus_region.capitalize()
        if focus not in FOCUS_CONFIGS:
            continue
        # deterministic stride subsampling (stride=1 -> every clip)
        focus_i[focus] += 1
        if (focus_i[focus] - 1) % args.stride != 0:
            continue
        if args.limit_files and n_seen[focus] >= args.limit_files:
            continue
        n_seen[focus] += 1

        dominant = batch_data.get("imucoco_dominant_hand", ["right"])[0]
        vids_dict = (imu_config.imucoco_right_dominant_person_3_standard_vids
                     if dominant == "right"
                     else imu_config.imucoco_left_dominant_person_3_standard_vids)

        gt_pose_glb_r6d = batch_data["pose_global"].to(device=device, non_blocking=True)
        gt_pose_local = batch_data["pose_local"].to(device=device, non_blocking=True)
        b_imu_all = batch_data["imu"].to(device=device, non_blocking=True)
        vel_init = batch_data["velocity_init"].to(device=device, non_blocking=True)
        seq_len = batch_data["sequence_lengths"]
        tran_gt = batch_data["tran"].to(device=device, non_blocking=True)

        cases = results[focus]
        for key in cases:
            devices = key[1]
            dev_idx = [DEVICE_INDEX[_base_device_name(n)] for n in devices]
            vid_list = [vids_dict[n] for n in devices]

            b_imu = b_imu_all[:, :, dev_idx]
            imucoco.set_current_device_coordinates(vertex_coordinates[vid_list])
            imucoco.buffer_placement_codes_with_current_devices(parallel=False)

            feat_m = imucoco.inference_time_forward_mesh(b_imu)
            glb_pose_pred, _, tran_out = poser.forward(
                x=feat_m, v_init=vel_init, glb_init=gt_pose_glb_r6d[:, 0],
                seq_len=seq_len, compute_tran="transpose")

            result_b = evaluator(
                pose_p=glb_pose_pred[0], pose_t=gt_pose_local[0],
                shape_p=None, shape_t=None,
                tran_p=tran_out, tran_t=tran_gt[0],
                instrumented_arm=None, instrumented_leg=None,
                is_predicted_pose_local=False, is_pose_p_r6d=False,
                is_pose_t_r6d=False)
            cases[key].append(result_b)

            loss_by_case[focus][key].append(
                lossmap.score(table_np, vid_list, joints=ip_vids.EVAL_JOINTS))

        if (batch_idx + 1) % 10 == 0:
            print(f"[ablation] {batch_idx + 1} files, {time.time() - t_start:.1f}s")

    # ---- aggregate ----
    rows = []
    for focus in FOCUS_CONFIGS:
        for key, per_file in results[focus].items():
            if not per_file:
                continue
            mean_res = compute_mean_results_by_placement(per_file)
            devices = key[1]
            row = {
                "focus": focus,
                "k": len(devices),
                "devices": "+".join(devices),
                "tags": ";".join(sorted(cases_by_focus[focus][key]["tags"])),
                "n_samples": len(per_file),
                "mean_loss": float(np.mean(loss_by_case[focus][key])),
            }
            row.update({k: v for k, v in mean_res.items()})
            rows.append(row)

    df = pd.DataFrame(rows)

    # ---- pooled "Overall" rows per k ----
    overall = []
    for k in sorted(set(df["k"])):
        sub = df[(df["focus"] != "Overall") & (df["k"] == k)]
        if len(sub) == 0:
            continue
        row = {"focus": "Overall", "k": k,
               "devices": "; ".join(f"{r.focus}:{r.devices}" for r in sub.itertuples()),
               "tags": "pooled", "n_samples": int(sub["n_samples"].sum()),
               "mean_loss": float(np.average(sub["mean_loss"], weights=sub["n_samples"]))}
        for col in ("GlobalAngularError", "LocalAngularError", "JointPositionError",
                    "VertexPositionError", "JitterPred", "JitterTrue",
                    "TranslationError1s", "TranslationError2s",
                    "TranslationError5s", "TranslationError10s"):
            if col in sub:
                row[col] = float(np.average(sub[col], weights=sub["n_samples"]))
        overall.append(row)
    df = pd.concat([df, pd.DataFrame(overall)], ignore_index=True)

    out_csv = os.path.join(args.out_dir, "ablation_real_gae.csv")
    df.to_csv(out_csv, index=False)
    print(f"[ablation] wrote {out_csv} ({len(df)} rows)")

    corr = compute_correlations(df)
    print("[ablation] loss-map vs real GAE correlation:", json.dumps(corr, indent=2))
    return df, corr, n_seen


def _pearson(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    if len(x) < 2 or x.std() == 0 or y.std() == 0:
        return float("nan")
    return float(np.corrcoef(x, y)[0, 1])


def _rankdata(a):
    a = np.asarray(a, float)
    order = np.argsort(a, kind="mergesort")
    ranks = np.empty(len(a), float)
    i = 0
    while i < len(a):
        j = i
        while j + 1 < len(a) and a[order[j + 1]] == a[order[i]]:
            j += 1
        avg = (i + j) / 2.0 + 1.0
        for t in range(i, j + 1):
            ranks[order[t]] = avg
        i = j + 1
    return ranks


def _spearman(x, y):
    return _pearson(_rankdata(x), _rankdata(y))


def compute_correlations(df):
    out = {}
    scopes = {"all": df[df["focus"] != "Overall"]}
    for focus in FOCUS_CONFIGS:
        scopes[focus] = df[df["focus"] == focus]
    for name, sub in scopes.items():
        sub = sub.dropna(subset=["mean_loss", GAE_KEY])
        if len(sub) < 2:
            out[name] = {"n": int(len(sub))}
            continue
        out[name] = {
            "n": int(len(sub)),
            "pearson_loss_vs_GAE": _pearson(sub["mean_loss"], sub[GAE_KEY]),
            "spearman_loss_vs_GAE": _spearman(sub["mean_loss"], sub[GAE_KEY]),
            "pearson_loss_vs_MPJPE": _pearson(sub["mean_loss"], sub[MPJPE_KEY]),
            "spearman_loss_vs_MPJPE": _spearman(sub["mean_loss"], sub[MPJPE_KEY]),
        }
    return out


# ---------------------------------------------------------------------------
# Edge benchmark
# ---------------------------------------------------------------------------
@torch.no_grad()
def _bench_once(imucoco, poser, device, k, T, warmup, iters, vid_list):
    vertex_coordinates = torch.tensor(imu_config.vertex_coordinates).float().to(device)
    imucoco.set_current_device_coordinates(vertex_coordinates[vid_list])
    imucoco.buffer_placement_codes_with_current_devices(parallel=False)

    imu = torch.randn(1, T, k, 9, device=device)
    v_init = torch.zeros(1, 24, 3, device=device)
    glb_init = torch.zeros(1, 24, 6, device=device)
    seq_len = [T]

    def step():
        feat = imucoco.inference_time_forward_mesh(imu)
        poser.forward(x=feat, v_init=v_init, glb_init=glb_init,
                      seq_len=seq_len, compute_tran=None)

    for _ in range(warmup):
        step()
    if device.type == "cuda":
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        baseline = torch.cuda.memory_allocated()

    times = []
    for _ in range(iters):
        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        step()
        if device.type == "cuda":
            torch.cuda.synchronize()
        times.append((time.perf_counter() - t0) * 1000.0)  # ms

    times = np.asarray(times)
    peak_mb = float("nan")
    if device.type == "cuda":
        peak_mb = (torch.cuda.max_memory_allocated() - baseline) / (1024 ** 2)
        torch.cuda.empty_cache()

    mean_ms = float(times.mean())
    return {
        "latency_ms_per_seq_mean": mean_ms,
        "latency_ms_per_seq_std": float(times.std()),
        "latency_ms_per_seq_min": float(times.min()),
        "ms_per_frame": mean_ms / T,
        "effective_fps": 1000.0 * T / mean_ms,
        "peak_vram_mb": peak_mb,
    }


def run_benchmark(args):
    _set_seed()
    table = lossmap.load(LOSS_MAP_PATH)
    all_names = list(ip_vids.RIGHT_DOMINANT.keys())
    bench_ts = [int(t) for t in args.bench_ts.split(",") if t.strip()]
    rows = []

    for dev_name, dev in (("cpu", torch.device("cpu")),
                          ("cuda", torch.device("cuda:0"))):
        if dev_name == "cuda" and not torch.cuda.is_available():
            print("[benchmark] CUDA unavailable, skipping GPU")
            continue
        print(f"[benchmark] building models on {dev_name} ...")
        imucoco, poser = build_models(dev)
        if dev_name == "cuda":
            torch.cuda.synchronize()
        for k in ABLATION_KS:
            subset = _best_subset("torso", k, all_names, table)
            vid_list = [ip_vids.RIGHT_DOMINANT[n] for n in subset]
            for T in bench_ts:
                iters = 10 if dev_name == "cuda" else 5
                res = _bench_once(imucoco, poser, dev, k, T,
                                  warmup=3, iters=iters, vid_list=vid_list)
                row = {
                    "device": dev_name,
                    "k": k,
                    "seq_len": T,
                    "devices": "+".join(subset),
                    "iters": iters,
                }
                row.update(res)
                rows.append(row)
                print(f"[benchmark] {dev_name} k={k} T={T}: "
                      f"{row['latency_ms_per_seq_mean']:.2f} ms/seq, "
                      f"{row['effective_fps']:.1f} FPS, "
                      f"{row['peak_vram_mb']:.0f} MB peak")
        del imucoco, poser
        if dev_name == "cuda":
            torch.cuda.empty_cache()

    df = pd.DataFrame(rows)
    out_csv = os.path.join(args.out_dir, "edge_benchmark.csv")
    df.to_csv(out_csv, index=False)
    print(f"[benchmark] wrote {out_csv} ({len(df)} rows)")
    return df


# ---------------------------------------------------------------------------
# Official results ingestion + summary
# ---------------------------------------------------------------------------
def load_official_results(official_csv, out_dir):
    if not os.path.exists(official_csv):
        return None, None
    df = pd.read_csv(official_csv)
    dst = os.path.join(out_dir, "hpe_official_results.csv")
    df.to_csv(dst, index=False)
    summary = {}
    if "focus" in df and GAE_KEY in df:
        summary = (df.groupby("focus")[GAE_KEY].mean().round(4).to_dict())
    return dst, summary


def main():
    parser = argparse.ArgumentParser(description="Phase-1 IMUCoCo evaluation")
    parser.add_argument("--mode", choices=["all", "ablation", "benchmark"],
                        default="all")
    parser.add_argument("--out-dir",
                        default=os.path.join(IMUPLACE_DIR, "out", "phase1"))
    parser.add_argument("--official-csv",
                        default=os.path.join(VENDOR_DIR, "exp_out", "hpe",
                                             "dtp_repro_v1_test_imucoco_results.csv"))
    parser.add_argument("--bench-ts", default="60,300",
                        help="comma separated sequence lengths for benchmark")
    parser.add_argument("--limit-files", type=int, default=0,
                        help="cap files per focus (debug); 0 = all")
    parser.add_argument("--stride", type=int, default=1,
                        help="deterministic per-focus file stride; 1 = full test set")
    args = parser.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"[main] torch {torch.__version__}, cuda available={torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"[main] gpu={torch.cuda.get_device_name(0)}")

    summary = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "cuda_available": torch.cuda.is_available(),
    }

    if args.mode in ("all", "ablation"):
        df, corr, n_seen = run_ablation(args, device)
        summary["ablation"] = {
            "csv": os.path.join(args.out_dir, "ablation_real_gae.csv"),
            "files_per_focus": n_seen,
            "correlations": corr,
            "table": df[["focus", "k", "devices", "tags", "n_samples",
                         "mean_loss", GAE_KEY, MPJPE_KEY, "JitterPred"]]
                    .round(4).to_dict(orient="records"),
        }

    if args.mode in ("all", "benchmark"):
        bench = run_benchmark(args)
        summary["benchmark"] = {
            "csv": os.path.join(args.out_dir, "edge_benchmark.csv"),
            "table": bench.round(3).to_dict(orient="records"),
        }

    official_path, official_gae = load_official_results(args.official_csv, args.out_dir)
    if official_path:
        summary["official_hpe"] = {
            "csv": official_path,
            "source_csv": args.official_csv,
            "mean_GAE_by_focus": official_gae,
        }

    out_json = os.path.join(args.out_dir, "phase1_summary.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print(f"[main] wrote {out_json}")


if __name__ == "__main__":
    main()
