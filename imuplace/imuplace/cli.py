"""Command line entry point: check / download / analyze."""

import argparse
import os
import sys

# shortcut: py310 links both MKL (numpy) and torch's OpenMP runtime; matplotlib
# rendering after torch loads the loss map triggers OMP error #15 and aborts the
# process. Drop this once the env has a single OpenMP runtime.
os.environ.setdefault('KMP_DUPLICATE_LIB_OK', 'TRUE')

# ``lossmap`` imports torch and ``report`` pulls matplotlib + pandas; keep both
# out of module scope so ``export-html`` stays a numpy-only sub-second call.
from . import advice, artifacts, presets, tolerance, vids, web_export

HERE = os.path.dirname(os.path.abspath(__file__))
PROJECT = os.path.dirname(HERE)


def default_artifacts_dir():
    return os.path.join(PROJECT, 'artifacts')


def default_out_dir():
    return os.path.join(PROJECT, 'out')


def cmd_check(args):
    ok = artifacts.check(default_artifacts_dir(), repo_dir=os.path.join(PROJECT, 'vendor', 'IMUCoCo'))
    return 0 if ok else 1


def cmd_download(args):
    artifacts.download_tier(default_artifacts_dir(), args.tier, proxy=args.proxy)
    return 0


def cmd_analyze(args):
    from . import lossmap, report
    path = artifacts.path_for(default_artifacts_dir(), 'loss_map')
    if not os.path.exists(path):
        print(f"missing {path}\nrun: python -m imuplace.cli download --tier v1", file=sys.stderr)
        return 1

    mesh = lossmap.load(path)
    out = default_out_dir()
    dominant = args.dominant

    ranking = advice.rank(mesh, dominant=dominant, k=tuple(args.k))
    top = ranking[0]['devices'].split('+')  # best of the smallest ranked size

    coverage = advice.coverage(mesh, top, dominant=dominant)
    per_joint = advice.suggest_for_joints(mesh, dominant=dominant, top=3)

    rank_csv, cov_csv, adv_csv = report.write_tables(out, ranking, coverage, per_joint, dominant)
    heat = report.plot_loss_heatmap(out, mesh, dominant)
    bars = report.plot_joint_losses(
        out, mesh, [tuple(vids.STANDARD), tuple(top)], dominant)

    print(f"loss map: {path}")
    print(f"\ntop placements by mean transfer loss, best per device count:")
    seen = set()
    for row in ranking:
        if row['n_devices'] in seen:
            continue
        seen.add(row['n_devices'])
        print(f"  n={row['n_devices']}  {row['mean_loss']:.4f}  "
              f"{row['devices']}   (worst joint j{row['worst_joint']})")

    print(f"\nbest set of the smallest ranked size: {'+'.join(top)}")
    print("  worst-served joints first:")
    evaluated = [r for r in coverage if r['evaluated']]
    for row in sorted(evaluated, key=lambda r: -r['loss'])[:8]:
        print(f"    j{row['joint']:<2} {row['served_by']:<10} loss={row['loss']:.4f}")

    print(f"\nwrote:\n  {rank_csv}\n  {cov_csv}\n  {adv_csv}\n  {heat}\n  {bars}")
    return 0


def cmd_analyze_v2(args):
    from . import lossmap, report
    path = artifacts.path_for(default_artifacts_dir(), 'loss_map')
    if not os.path.exists(path):
        print(f"missing {path}\nrun: python -m imuplace.cli download --tier v1", file=sys.stderr)
        return 1

    mesh = lossmap.load(path)
    out = default_out_dir()
    dominants = ('right', 'left') if args.dominant == 'both' else (args.dominant,)
    sizes = tuple(args.k)

    tol_rows = tolerance.tolerance_table(mesh, dominants=dominants)
    tol_csv, tol_json = report.write_csv_json(out, tol_rows, 'tolerance_2cm_5cm')

    marg_rows = []
    for dominant in dominants:
        marg_rows.extend(advice.marginal_gain(mesh, dominant=dominant, k=sizes))
    marg_csv, marg_json = report.write_csv_json(out, marg_rows, 'marginal_gain')
    marg_png = report.plot_marginal_gain(out, marg_rows)

    rec_rows = presets.recommendation_table(
        mesh, dominants=dominants, k=sizes, top=args.top)
    rec_csv, rec_json = report.write_csv_json(out, rec_rows, 'preset_recommendations')

    print(f"loss map: {path}")
    print("\nD1 tolerance (2 cm / 5 cm) -- most tolerant and most sensitive:")
    for dominant in dominants:
        for radius in (0.02, 0.05):
            sub = [r for r in tol_rows
                   if r['dominant'] == dominant and r['radius_m'] == radius]
            best = min(sub, key=lambda r: r['max_pct_increase'])
            worst = max(sub, key=lambda r: r['max_pct_increase'])
            print(f"  [{dominant} {radius * 100:.0f} cm] "
                  f"tolerant {best['placement']} ({best['max_pct_increase']:+.1f}%), "
                  f"sensitive {worst['placement']} ({worst['max_pct_increase']:+.1f}%)")

    print("\nD2 marginal gain (best mean loss per device count):")
    for dominant in dominants:
        sub = [r for r in marg_rows if r['dominant'] == dominant]
        for row in sub:
            nxt = ('  next -%.4f' % row['next_delta_loss']
                   if row['next_delta_loss'] is not None else '')
            print(f"  [{dominant}] k={row['k']}  {row['mean_loss']:.4f}  "
                  f"{row['devices']}{nxt}")

    print("\nP5 presets (best k=3 placement per preset):")
    for preset in presets.PRESETS:
        label = presets.PRESETS[preset]['label']
        for dominant in dominants:
            sub = [r for r in rec_rows if r['preset'] == preset
                   and r['dominant'] == dominant and r['k'] == 3]
            if sub:
                top = min(sub, key=lambda r: r['weighted_loss'])
                print(f"  {label} [{dominant}] {top['devices']}  "
                      f"weighted={top['weighted_loss']:.4f}")

    print(f"\nwrote:\n  {tol_csv}\n  {tol_json}\n  {marg_csv}\n  {marg_json}"
          f"\n  {marg_png}\n  {rec_csv}\n  {rec_json}")
    return 0


def cmd_export_html(args):
    path = artifacts.path_for(default_artifacts_dir(), 'loss_map')
    if not os.path.exists(path):
        print(f"missing {path}\nrun: python -m imuplace.cli download --tier v1", file=sys.stderr)
        return 1

    out = web_export.export_html(out=args.out, loss_map=path,
                                 phase1=args.phase1_summary)
    with open(out, encoding='utf-8') as f:
        n = len(f.read())
    phase1 = 'embedded' if web_export.load_phase1(args.phase1_summary) else 'pending'
    print(f"wrote {out} ({n} B, phase1 {phase1})")
    return 0


def main(argv=None):
    # Windows consoles default to GBK; the project path is non-ASCII and would mojibake.
    if hasattr(sys.stdout, 'reconfigure'):
        sys.stdout.reconfigure(encoding='utf-8')

    p = argparse.ArgumentParser(prog='imuplace',
                                description='IMUCoCo placement analysis (v1 + v2)')
    sub = p.add_subparsers(dest='cmd', required=True)

    c = sub.add_parser('check', help='report which artifacts are present')
    c.set_defaults(func=cmd_check)

    d = sub.add_parser('download', help='fetch official artifacts into ./artifacts')
    d.add_argument('--tier', choices=sorted(artifacts.TIERS), default='v1')
    d.add_argument('--proxy', default=None, help='e.g. http://127.0.0.1:7890')
    d.set_defaults(func=cmd_download)

    a = sub.add_parser('analyze', help='rank placements from the loss map')
    a.add_argument('--dominant', choices=['right', 'left'], default='right')
    a.add_argument('--k', type=int, nargs='+', default=[1, 2, 3], help='subset sizes to rank')
    a.add_argument('--top', type=int, default=10, help='rows to print')
    a.set_defaults(func=cmd_analyze)

    v = sub.add_parser('analyze-v2',
                       help='D1 tolerance + D2 marginal gain + P5 scenario presets')
    v.add_argument('--dominant', choices=['right', 'left', 'both'], default='both')
    v.add_argument('--k', type=int, nargs='+', default=[1, 2, 3, 4, 5, 6],
                   help='device counts to optimize (default 1..6)')
    v.add_argument('--top', type=int, default=5,
                   help='rows kept per preset/device count')
    v.set_defaults(func=cmd_analyze_v2)

    h = sub.add_parser('export-html',
                      help='Phase 2.4: self-contained advisor page (products A+B+C)')
    h.add_argument('--out', default=web_export.DEFAULT_OUT)
    h.add_argument('--phase1-summary', default=web_export.DEFAULT_PHASE1,
                   help='optional; phase1_summary.json from the GPU run')
    h.set_defaults(func=cmd_export_html)

    args = p.parse_args(argv)
    return args.func(args)


if __name__ == '__main__':
    raise SystemExit(main())
