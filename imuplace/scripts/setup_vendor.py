"""Bootstrap the upstream IMUCoCo vendor repository for full Phase 1/3 reproduction.

This script keeps ``vendor/IMUCoCo`` out of git while making reproduction
repeatable in one command:
1. Clones https://github.com/cmusmashlab/IMUCoCo.git at the pinned commit.
2. Applies ``vendor_patch/path_config.py`` so relative paths resolve locally.
3. Links/copies downloaded checkpoints from ``artifacts/`` into
   ``vendor/IMUCoCo/saved_checkpoints/``.
4. Extracts ``artifacts/imucoco_dataset_12.zip`` into
   ``vendor/IMUCoCo/datasets/raw/`` without double-nesting ``IMUCoCo/``.
5. Checks whether ``vendor/IMUCoCo/smpl/SMPL_MALE.pkl`` is in place.

Usage:
    python imuplace/scripts/setup_vendor.py
    python imuplace/scripts/setup_vendor.py --skip-clone   # if already cloned
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import zipfile

UPSTREAM_URL = "https://github.com/cmusmashlab/IMUCoCo.git"
PINNED_COMMIT = "d7dd17c70abccfc63935ce9e25452c6d312df630"

THIS_DIR = os.path.dirname(os.path.abspath(__file__))
IMUPLACE_ROOT = os.path.dirname(THIS_DIR)
VENDOR_DIR = os.path.join(IMUPLACE_ROOT, "vendor", "IMUCoCo")
PATCH_CFG = os.path.join(IMUPLACE_ROOT, "vendor_patch", "path_config.py")
ARTIFACTS_DIR = os.path.join(IMUPLACE_ROOT, "artifacts")


def clone_upstream(skip_clone: bool) -> None:
    if os.path.exists(VENDOR_DIR):
        print(f"[vendor] already exists: {VENDOR_DIR}")
        return
    if skip_clone:
        raise FileNotFoundError(f"--skip-clone set, but missing: {VENDOR_DIR}")
    os.makedirs(os.path.dirname(VENDOR_DIR), exist_ok=True)
    print(f"[vendor] cloning {UPSTREAM_URL} -> {VENDOR_DIR}")
    subprocess.run(["git", "clone", UPSTREAM_URL, VENDOR_DIR], check=True)
    subprocess.run(["git", "-C", VENDOR_DIR, "checkout", PINNED_COMMIT], check=True)


def apply_patch() -> None:
    if not os.path.exists(PATCH_CFG):
        raise FileNotFoundError(f"missing patch config: {PATCH_CFG}")
    dst = os.path.join(VENDOR_DIR, "path_config.py")
    shutil.copy2(PATCH_CFG, dst)
    print(f"[patch] applied {PATCH_CFG} -> {dst}")


def sync_checkpoints() -> None:
    ckpt_dir = os.path.join(VENDOR_DIR, "saved_checkpoints")
    os.makedirs(ckpt_dir, exist_ok=True)
    for name in ("all_error_loss_map.pth", "imucoco_best.pth", "poser_dtp_best.pth"):
        src = os.path.join(ARTIFACTS_DIR, name)
        dst = os.path.join(ckpt_dir, name)
        if not os.path.exists(src):
            print(f"[ckpt] missing in artifacts/: {name} (run download --tier hpe)")
            continue
        if os.path.exists(dst) and os.path.getsize(dst) == os.path.getsize(src):
            print(f"[ckpt] already present: {name}")
            continue
        shutil.copy2(src, dst)
        print(f"[ckpt] copied {name} -> saved_checkpoints/")


def extract_dataset() -> None:
    zip_path = os.path.join(ARTIFACTS_DIR, "imucoco_dataset_12.zip")
    raw_dir = os.path.join(VENDOR_DIR, "datasets", "raw")
    target_dir = os.path.join(raw_dir, "IMUCoCo")
    if os.path.exists(target_dir) and any(os.scandir(target_dir)):
        print(f"[dataset] already extracted: {target_dir}")
        return
    if not os.path.exists(zip_path):
        print(f"[dataset] missing zip: {zip_path} (run download --tier hpe)")
        return
    os.makedirs(raw_dir, exist_ok=True)
    with zipfile.ZipFile(zip_path) as zf:
        top_levels = {n.split("/")[0] for n in zf.namelist() if n.strip("/")}
        dest = raw_dir if top_levels == {"IMUCoCo"} else target_dir
        os.makedirs(dest, exist_ok=True)
        print(f"[dataset] extracting {zip_path} -> {dest}")
        zf.extractall(dest)


def check_smpl() -> None:
    smpl_path = os.path.join(VENDOR_DIR, "smpl", "SMPL_MALE.pkl")
    if os.path.exists(smpl_path):
        print(f"[smpl] ok: {smpl_path}")
    else:
        print(
            "[smpl] MISSING: vendor/IMUCoCo/smpl/SMPL_MALE.pkl\n"
            "       Register at https://smpl.is.tue.mpg.de, download SMPL for Python,\n"
            "       and place SMPL_MALE.pkl at the path above (strip chumpy arrays if using Py3.10+)."
        )


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--skip-clone", action="store_true",
                    help="Skip git clone if vendor/IMUCoCo already exists.")
    args = ap.parse_args()

    clone_upstream(args.skip_clone)
    apply_patch()
    sync_checkpoints()
    extract_dataset()
    check_smpl()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
