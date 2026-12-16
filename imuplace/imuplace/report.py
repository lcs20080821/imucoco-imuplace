"""CSV + figure output. matplotlib only, no 3D or SMPL geometry."""

import json
import os

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from . import vids


def write_tables(out_dir, ranking, coverage_rows, advice_by_joint, dominant):
    os.makedirs(out_dir, exist_ok=True)
    rank_path = os.path.join(out_dir, 'placement_ranking.csv')
    pd.DataFrame(ranking).to_csv(rank_path, index=False)

    cov_path = os.path.join(out_dir, 'joint_coverage.csv')
    pd.DataFrame(coverage_rows).to_csv(cov_path, index=False)

    adv_rows = []
    for j, entries in advice_by_joint.items():
        for rank_i, (name, loss) in enumerate(entries, start=1):
            adv_rows.append({'joint': j, 'rank': rank_i, 'device': name, 'loss': loss})
    adv_path = os.path.join(out_dir, 'per_joint_advice.csv')
    pd.DataFrame(adv_rows).to_csv(adv_path, index=False)
    return rank_path, cov_path, adv_path


def write_csv_json(out_dir, records, stem):
    """Write ``records`` (list of dicts) as both ``<stem>.csv`` and ``<stem>.json``."""
    os.makedirs(out_dir, exist_ok=True)
    csv_path = os.path.join(out_dir, stem + '.csv')
    json_path = os.path.join(out_dir, stem + '.json')
    pd.DataFrame(records).to_csv(csv_path, index=False)
    with open(json_path, 'w', encoding='utf-8') as f:
        json.dump(records, f, ensure_ascii=False, indent=2)
    return csv_path, json_path


def plot_marginal_gain(out_dir, rows):
    """D2: mean loss vs device count, one line per dominant hand, gains annotated."""
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    for idx, dominant in enumerate(sorted({r['dominant'] for r in rows})):
        sub = sorted((r for r in rows if r['dominant'] == dominant),
                     key=lambda r: r['k'])
        ks = [r['k'] for r in sub]
        loss = [r['mean_loss'] for r in sub]
        line, = ax.plot(ks, loss, marker='o', label=dominant)
        for r in sub:
            if r['next_delta_loss'] is not None:
                ax.annotate(f"-{r['next_delta_loss']:.4f}",
                            (r['k'], r['mean_loss']), textcoords='offset points',
                            xytext=(0, 9 if idx == 0 else -15), ha='center',
                            fontsize=7, color=line.get_color())
        std3 = sub[0]['standard3_loss']
        ax.axhline(std3, ls='--', lw=1, color=line.get_color(), alpha=0.45)
        ax.annotate(f'standard 3 ({dominant}): {std3:.4f}',
                    (max(ks) if idx == 0 else min(ks), std3),
                    textcoords='offset points',
                    xytext=(-4, 4) if idx == 0 else (4, -10),
                    ha='right' if idx == 0 else 'left',
                    fontsize=7, color=line.get_color(), alpha=0.8)
    ax.set_xlabel('number of IMUs (k)')
    ax.set_ylabel('best mean transfer loss over 17 eval joints')
    ax.set_title('D2 marginal gain: what one more IMU buys')
    ax.set_xticks([1, 2, 3, 4, 5, 6])
    ax.margins(y=0.14)
    ax.legend(fontsize=8)
    fig.tight_layout()
    path = os.path.join(out_dir, 'marginal_gain.png')
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return path


def plot_loss_heatmap(out_dir, mesh_transfer_loss, dominant):
    """24 joints x candidate placements, with the best device per joint marked."""
    table = vids.candidates(dominant)
    names = list(table)
    sub = mesh_transfer_loss[:, [table[n] for n in names]]
    best = np.argmin(sub, axis=1)

    fig, ax = plt.subplots(figsize=(9, 7))
    im = ax.imshow(sub, aspect='auto', cmap='viridis')
    ax.set_xticks(range(len(names)))
    ax.set_xticklabels(names, rotation=90, fontsize=8)
    ax.set_yticks(range(vids.NUM_JOINTS))
    ax.set_yticklabels([f'j{j}' for j in range(vids.NUM_JOINTS)], fontsize=8)
    ax.set_xlabel('placement')
    ax.set_ylabel('joint node')
    ax.set_title('IMU->joint transfer loss (darker = better proxy)')
    for j in range(vids.NUM_JOINTS):
        ax.plot(best[j], j, marker='o', ms=4, mfc='none', mec='red', mew=1.0)
        if j not in vids.EVAL_JOINTS:
            ax.axhspan(j - 0.5, j + 0.5, color='white', alpha=0.25, lw=0)
    fig.colorbar(im, ax=ax, label='loss')
    fig.tight_layout()
    path = os.path.join(out_dir, 'loss_heatmap.png')
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return path


def plot_joint_losses(out_dir, mesh_transfer_loss, device_sets, dominant):
    """Per-joint loss for a few named device sets -- shows the blind spots."""
    table = vids.candidates(dominant)
    fig, ax = plt.subplots(figsize=(9, 4))
    width = 0.8 / max(1, len(device_sets))
    for i, names in enumerate(device_sets):
        losses = mesh_transfer_loss[:, [table[n] for n in names]].min(axis=1)
        ax.bar(np.arange(vids.NUM_JOINTS) + i * width, losses, width, label='+'.join(names))
    ax.set_xticks(np.arange(vids.NUM_JOINTS) + 0.4)
    ax.set_xticklabels([f'{j}' for j in range(vids.NUM_JOINTS)], fontsize=7)
    ax.set_xlabel('joint node (0=pelvis)')
    ax.set_ylabel('transfer loss')
    ax.set_title('Per-joint loss: higher bar = the model must guess this joint')
    ax.legend(fontsize=7)
    fig.tight_layout()
    path = os.path.join(out_dir, 'joint_losses.png')
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return path
