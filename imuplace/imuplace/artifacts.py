"""Artifact fetching and readiness checks.

Everything is downloaded into ``artifacts/`` (gitignored) so nothing lands in the
user's home directory or the official repo checkout.
"""

import os
import sys
import urllib.request

BASE = 'https://synergylabs.org/haozhe/'

ARTIFACTS = {
    # name: (filename, expected bytes or None)
    'loss_map': ('all_error_loss_map.pth', 663094),
    'imucoco': ('imucoco_best.pth', 90256731),
    'poser': ('poser_dtp_best.pth', 134464122),
    'dataset': ('imucoco_dataset_12.zip', 774973616),
}

# What each experiment tier needs. v1 = loss map only.
TIERS = {
    'v1': ['loss_map'],
    'hpe': ['loss_map', 'imucoco', 'poser', 'dataset'],
}


def path_for(artifacts_dir, name):
    return os.path.join(artifacts_dir, ARTIFACTS[name][0])


def download(artifacts_dir, name, proxy=None):
    """Fetch one artifact. Skips if already present at the expected size."""
    filename, expected = ARTIFACTS[name]
    dest = os.path.join(artifacts_dir, filename)
    if os.path.exists(dest) and (expected is None or os.path.getsize(dest) == expected):
        print(f"  {filename}: already present ({os.path.getsize(dest)} B)")
        return dest

    os.makedirs(artifacts_dir, exist_ok=True)
    url = BASE + filename
    print(f"  {filename}: downloading {url}")
    if proxy:
        opener = urllib.request.build_opener(
            urllib.request.ProxyHandler({'http': proxy, 'https': proxy}))
    else:
        opener = urllib.request.build_opener()

    tmp = dest + '.part'
    try:
        with opener.open(url, timeout=60) as r, open(tmp, 'wb') as f:
            total = int(r.headers.get('Content-Length', 0)) or expected or 0
            done = 0
            while True:
                chunk = r.read(1 << 20)
                if not chunk:
                    break
                f.write(chunk)
                done += len(chunk)
                if total:
                    pct = 100 * done / total
                    print(f"\r    {pct:5.1f}%  {done/1e6:7.1f}/{total/1e6:.1f} MB", end='')
        print()
        if expected is not None and os.path.getsize(tmp) != expected:
            raise RuntimeError(
                f"size mismatch for {filename}: got {os.path.getsize(tmp)}, expected {expected}")
        os.replace(tmp, dest)
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)
    return dest


def download_tier(artifacts_dir, tier, proxy=None):
    for name in TIERS[tier]:
        download(artifacts_dir, name, proxy)


def check(artifacts_dir, repo_dir=None):
    """Print what is present/missing. Returns True if v1 can run."""
    print(f"artifacts dir: {artifacts_dir}")
    ok_v1 = True
    for tier, names in TIERS.items():
        print(f"[{tier}]")
        for name in names:
            filename, expected = ARTIFACTS[name]
            p = os.path.join(artifacts_dir, filename)
            if not os.path.exists(p):
                print(f"  MISSING  {filename}")
                if tier == 'v1':
                    ok_v1 = False
                continue
            size = os.path.getsize(p)
            if expected is not None and size != expected:
                print(f"  PARTIAL  {filename} ({size} / {expected} B)")
                if tier == 'v1':
                    ok_v1 = False
            else:
                print(f"  ok       {filename} ({size} B)")

    smpl = os.path.join(repo_dir, 'smpl', 'SMPL_MALE.pkl') if repo_dir else None
    print('[external]')
    print(f"  {'ok      ' if smpl and os.path.exists(smpl) else 'MISSING '} SMPL_MALE.pkl"
          + ('' if smpl else '  (register at https://smpl.is.tue.mpg.de)'))

    if not ok_v1:
        print("\nv1 needs: python -m imuplace.cli download --tier v1 [--proxy http://127.0.0.1:7890]")
    return ok_v1
