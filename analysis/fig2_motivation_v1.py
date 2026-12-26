"""APAVA Figure 2 diagnostics. Frozen checkpoints, official TEST masks."""
import argparse
import json
import subprocess
import sys
import traceback
from pathlib import Path

import numpy as np
import pandas as pd

SEEDS = (42, 43, 44, 45, 46)
MASK_SEEDS = (2026, 2027, 2028, 2029, 2030)
RATIOS = (0.1, 0.3, 0.5, 0.7)
OUT = Path('logs/FIG2_MOTIVATION_FINAL_V1')


def decision_margin(logits, y):
    true_logit = logits.gather(1, y[:, None]).squeeze(1)
    rival = logits.clone()
    rival.scatter_(1, y[:, None], -float('inf'))
    return true_logit - rival.max(dim=1).values


def relative_l2(a, b):
    return (a - b).norm(dim=1) / b.norm(dim=1).clamp_min(1e-8)


def cosine_shift(a, b):
    import torch.nn.functional as F
    return 1.0 - F.cosine_similarity(a, b, dim=1, eps=1e-8)


def run_seed(seed, smoke=False):
    import torch
    from evamc import protocol as official
    from evamc import backbone as ad
    from evamc import repair_apava_ptb as expand
    from evamc.evaluate import (
        load_evidence, evidence_ckpt
    )

    torch.set_num_threads(4)
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable')

    if not evidence_ckpt(
        'APAVA', seed, 'EvidenceMargin'
    ).is_file():
        raise FileNotFoundError(
            evidence_ckpt('APAVA', seed, 'EvidenceMargin')
        )

    model, loader, device = official.load_test('APAVA', seed)
    model.eval().requires_grad_(False)

    reference, unused_topk = official.build_adapters(
        'APAVA', seed, model, loader, device
    )
    del unused_topk
    reference.eval().requires_grad_(False)

    module = load_evidence(
        'APAVA', seed, 'EvidenceMargin',
        model, loader, device
    )
    module.eval().requires_grad_(False)

    ratios = (0.5,) if smoke else RATIOS
    mask_seeds = (2026,) if smoke else MASK_SEEDS
    frames = []

    for ratio in ratios:
        for mask_seed in mask_seeds:
            generator = torch.Generator(device='cpu')
            generator.manual_seed(mask_seed)
            sample_index = 0

            for batch_index, batch in enumerate(loader):
                x = batch[0].float().to(device)
                y_input = batch[1].to(device)
                b, t, c = x.shape

                xm, mask = official.apply_test_mask(
                    x, ratio, generator
                )
                fullmask = torch.ones_like(mask)

                with torch.inference_mode():
                    # (a) Reconstruction versus decision-margin gain
                    xr, _ = reference(xm, mask)

                    base = expand.forward_logits(
                        model, 'APAVA', xm, mask, xm, False
                    )
                    repaired = expand.forward_logits(
                        model, 'APAVA', xm, mask, xr, True
                    )

                    y = official.get_labels(
                        'APAVA', y_input,
                        base.shape[-1], device
                    ).reshape(-1).long()

                    delta = module(
                        xm, mask, base, repaired
                    )
                    filled = xr + delta

                    missing = (~mask).unsqueeze(1).to(x.dtype)
                    missing_count = (
                        missing.sum(dim=(1, 2)) * t
                    )
                    if (missing_count == 0).any():
                        raise RuntimeError(
                            'Expected missing channels'
                        )

                    reconstruction_mse = (
                        (((xr - x) ** 2) * missing)
                        .sum(dim=(1, 2))
                        / missing_count
                    )

                    margin_gain = (
                        decision_margin(repaired, y)
                        - decision_margin(base, y)
                    )

                    # (b) Same tokens, different pooling
                    full_tokens = ad.get_channel_tokens(
                        model, x, fullmask
                    )
                    missing_tokens = ad.get_channel_tokens(
                        model, xm, mask
                    )

                    if (
                        missing_tokens.ndim != 3
                        or missing_tokens.shape[1] != c
                    ):
                        raise RuntimeError(
                            'Expected tokens [B,C,D], got '
                            + str(tuple(missing_tokens.shape))
                        )

                    full_z = ad.observed_set_pool(
                        full_tokens, fullmask
                    )
                    osp_z = ad.observed_set_pool(
                        missing_tokens, mask
                    )
                    naive_z = missing_tokens.mean(dim=1)

                    shift_osp = relative_l2(osp_z, full_z)
                    shift_naive = relative_l2(naive_z, full_z)
                    cos_osp = cosine_shift(osp_z, full_z)
                    cos_naive = cosine_shift(naive_z, full_z)

                    # (c) Same trained classifier, different
                    # temporal-branch weights (post-hoc probes)
                    temp = model.temporal_encoder(
                        filled
                    ).mean(dim=1)

                    q = mask.float().mean(
                        dim=1, keepdim=True
                    ).to(temp.dtype)

                    channel_logits = model.projector(
                        osp_z
                    )
                    q_logits = model.projector(
                        osp_z + q * temp
                    )
                    one_logits = model.projector(
                        osp_z + temp
                    )

                    contribution_q = (
                        decision_margin(q_logits, y)
                        - decision_margin(channel_logits, y)
                    )
                    contribution_one = (
                        decision_margin(one_logits, y)
                        - decision_margin(channel_logits, y)
                    )
                    q_vs_one = (
                        decision_margin(q_logits, y)
                        - decision_margin(one_logits, y)
                    )

                    # Verify that the diagnostic matches the
                    # project's actual APAVA RBR forward.
                    if batch_index == 0:
                        actual_final = expand.forward_logits(
                            model, 'APAVA',
                            xm, mask, filled, True
                        )
                        err = (
                            (actual_final - q_logits)
                            .abs().max().item()
                        )
                        if err > 2e-4:
                            raise RuntimeError(
                                f'RBR forward mismatch {err:.6f}'
                            )

                frame = pd.DataFrame({
                    'train_seed': np.full(b, seed),
                    'mask_seed': np.full(b, mask_seed),
                    'ratio': np.full(b, ratio),
                    'sample_index': np.arange(
                        sample_index, sample_index + b
                    ),
                    'label': y.cpu().numpy(),
                    'recon_mse': reconstruction_mse.cpu().numpy(),
                    'repair_margin_gain': margin_gain.cpu().numpy(),
                    'shift_osp_relL2': shift_osp.cpu().numpy(),
                    'shift_naive_relL2': shift_naive.cpu().numpy(),
                    'shift_osp_cos': cos_osp.cpu().numpy(),
                    'shift_naive_cos': cos_naive.cpu().numpy(),
                    'margin_contribution_q':
                        contribution_q.cpu().numpy(),
                    'margin_contribution_alpha1':
                        contribution_one.cpu().numpy(),
                    'margin_q_minus_alpha1':
                        q_vs_one.cpu().numpy(),
                    'observed_fraction':
                        q.squeeze(1).cpu().numpy()
                })

                numeric = frame.select_dtypes(
                    include='number'
                ).to_numpy()

                if not np.isfinite(numeric).all():
                    raise RuntimeError(
                        'Nonfinite numerical diagnostics'
                    )

                frames.append(frame)
                sample_index += b

                if smoke:
                    break

            print(
                f'[SEED {seed}] ratio={ratio:.0%} '
                f'mask={mask_seed} n={sample_index}',
                flush=True
            )

    output = OUT / (
        'SMOKE_seed42.csv' if smoke
        else f'seed{seed}_raw.csv'
    )
    output.parent.mkdir(
        parents=True, exist_ok=True
    )

    df = pd.concat(frames, ignore_index=True)
    df.to_csv(output, index=False)

    print(
        f'[SAVED] {output} {len(df)} rows',
        flush=True
    )


def make_summary():
    files = [
        OUT / f'seed{s}_raw.csv' for s in SEEDS
    ]
    missing = [
        str(p) for p in files if not p.exists()
    ]
    if missing:
        raise FileNotFoundError(
            'Incomplete seed results: '
            + ', '.join(missing)
        )

    raw = pd.concat(
        [pd.read_csv(f) for f in files],
        ignore_index=True
    )

    groups = raw.groupby(
        ['train_seed', 'mask_seed', 'ratio'],
        sort=True
    )

    expected_pairs = (
        len(SEEDS) * len(MASK_SEEDS) * len(RATIOS)
    )
    if groups.ngroups != expected_pairs:
        raise RuntimeError(
            f'Expected {expected_pairs} groups, '
            f'found {groups.ngroups}'
        )

    records = []

    for (seed, ms, r), part in groups:
        rho = (
            part['recon_mse'].rank().corr(
                part['repair_margin_gain'].rank()
            )
        )

        records.append({
            'train_seed': seed,
            'mask_seed': ms,
            'ratio': r,
            'N': len(part),
            'rho_recon_vs_margin': rho,
            'mean_recon_mse': part.recon_mse.mean(),
            'mean_repair_margin_gain':
                part.repair_margin_gain.mean(),
            'mean_shift_osp_relL2':
                part.shift_osp_relL2.mean(),
            'mean_shift_naive_relL2':
                part.shift_naive_relL2.mean(),
            'mean_shift_osp_cos':
                part.shift_osp_cos.mean(),
            'mean_shift_naive_cos':
                part.shift_naive_cos.mean(),
            'osp_less_shift_fraction':
                (
                    part.shift_osp_relL2
                    < part.shift_naive_relL2
                ).mean(),
            'q_temporal_positive_fraction':
                (
                    part.margin_contribution_q > 1e-7
                ).mean(),
            'q_temporal_negative_fraction':
                (
                    part.margin_contribution_q < -1e-7
                ).mean(),
            'alpha1_temporal_positive_fraction':
                (
                    part.margin_contribution_alpha1 > 1e-7
                ).mean(),
            'mean_q_temporal_margin_gain':
                part.margin_contribution_q.mean(),
            'mean_alpha1_temporal_margin_gain':
                part.margin_contribution_alpha1.mean(),
            'mean_q_minus_alpha1_margin':
                part.margin_q_minus_alpha1.mean()
        })

    paired = pd.DataFrame(records)

    by_seed = (
        paired.groupby(
            ['train_seed', 'ratio'], as_index=False
        ).mean(numeric_only=True)
    )

    numeric = [
        c for c in paired.columns
        if c not in (
            'train_seed', 'mask_seed', 'ratio'
        )
    ]

    means = (
        by_seed.groupby('ratio')[numeric]
        .mean().add_suffix('_mean')
    )
    sds = (
        by_seed.groupby('ratio')[numeric]
        .std(ddof=1).add_suffix('_sd')
    )

    summary = pd.concat(
        [means, sds], axis=1
    ).reset_index()

    OUT.mkdir(parents=True, exist_ok=True)

    paired.to_csv(
        OUT / 'per_mask_statistics.csv',
        index=False
    )
    by_seed.to_csv(
        OUT / 'per_train_seed_statistics.csv',
        index=False
    )
    summary.to_csv(
        OUT / 'figure2_summary.csv',
        index=False
    )

    print(
        '\n===== FIGURE 2 SUMMARY =====',
        flush=True
    )

    cols = [
        'ratio',
        'rho_recon_vs_margin_mean',
        'mean_shift_osp_relL2_mean',
        'mean_shift_naive_relL2_mean',
        'q_temporal_positive_fraction_mean',
        'q_temporal_negative_fraction_mean',
        'mean_q_minus_alpha1_margin_mean'
    ]

    print(
        summary[cols].round(4).to_string(
            index=False
        ),
        flush=True
    )

    make_plot(raw, summary)


def make_plot(raw, summary):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    plt.rcParams.update({
        'font.size': 9,
        'axes.spines.top': False,
        'axes.spines.right': False,
        'savefig.facecolor': 'white'
    })

    blue = '#73949D'
    ochre = '#B88B78'
    gray = '#9C9FA4'

    fig, axs = plt.subplots(
        1, 3,
        figsize=(15.4, 4.1),
        constrained_layout=True
    )

    # (a): Preselected seed/mask pair for scatter
    subset = raw[
        (raw.train_seed == 42)
        & (raw.mask_seed == 2026)
        & (np.isclose(raw.ratio, 0.5))
    ]

    if len(subset) > 1800:
        subset = subset.sample(
            n=1800, random_state=2026
        )

    col = np.where(
        subset.repair_margin_gain.to_numpy() >= 0,
        blue, ochre
    )

    axs[0].scatter(
        subset.recon_mse,
        subset.repair_margin_gain,
        s=6,
        alpha=0.25,
        color=col,
        linewidths=0
    )

    rho = (
        subset.recon_mse.rank().corr(
            subset.repair_margin_gain.rank()
        )
    )

    axs[0].axhline(
        0, color=gray, lw=0.8, ls='--'
    )

    axs[0].text(
        0.04, 0.96,
        f'Seed 42 / mask 2026 / 50%\n'
        f'Spearman rho = {rho:.3f}',
        transform=axs[0].transAxes,
        va='top',
        fontsize=8
    )

    axs[0].set_xlabel(
        'Missing-channel reconstruction MSE'
    )
    axs[0].set_ylabel(
        'Repair decision-margin gain'
    )
    axs[0].set_title(
        '(a) Reconstruction–decision mismatch'
    )

    # (b): Mean and SD across training seeds
    x = summary.ratio.to_numpy() * 100

    for key, label, color in (
        (
            'mean_shift_naive_relL2',
            'Naive mean pooling', ochre
        ),
        (
            'mean_shift_osp_relL2',
            'Observed-set pooling', blue
        )
    ):
        axs[1].errorbar(
            x,
            summary[f'{key}_mean'],
            yerr=summary[f'{key}_sd'],
            marker='o',
            capsize=3,
            lw=1.5,
            color=color,
            label=label
        )

    axs[1].set_xlabel(
        'Missing-channel ratio (%)'
    )
    axs[1].set_ylabel(
        'Relative L2 drift from full view'
    )
    axs[1].set_xticks(x)
    axs[1].legend(
        frameon=False, fontsize=8
    )
    axs[1].set_title(
        '(b) Aggregation sensitivity'
    )

    # (c): Positive and negative margin contributions
    pos = (
        summary.q_temporal_positive_fraction_mean
        .to_numpy() * 100
    )
    neg = (
        summary.q_temporal_negative_fraction_mean
        .to_numpy() * 100
    )

    axs[2].bar(
        x, pos,
        width=13,
        color=blue,
        label='Positive margin effect'
    )
    axs[2].bar(
        x, neg,
        bottom=pos,
        width=13,
        color=ochre,
        label='Negative margin effect'
    )

    axs[2].set_ylim(0, 100)
    axs[2].set_xticks(x)
    axs[2].set_xlabel(
        'Missing-channel ratio (%)'
    )
    axs[2].set_ylabel(
        'Proportion of samples (%)'
    )
    axs[2].legend(
        frameon=False, fontsize=8
    )
    axs[2].set_title(
        '(c) Temporal-branch sensitivity'
    )

    fig.savefig(
        OUT / 'figure2_motivation_draft.png',
        dpi=300,
        bbox_inches='tight'
    )
    fig.savefig(
        OUT / 'figure2_motivation_draft.svg',
        bbox_inches='tight'
    )
    plt.close(fig)

    print(
        '[FIGURE] figure2_motivation_draft.png / .svg',
        flush=True
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        '--mode',
        choices=['smoke', 'seed', 'all', 'summary'],
        default='all'
    )
    ap.add_argument(
        '--seed',
        type=int,
        choices=SEEDS,
        default=42
    )
    args = ap.parse_args()

    if args.mode == 'smoke':
        run_seed(42, smoke=True)

    elif args.mode == 'seed':
        run_seed(args.seed)

    elif args.mode == 'summary':
        make_summary()

    else:
        OUT.mkdir(
            parents=True, exist_ok=True
        )
        failures = []

        for seed in SEEDS:
            path = OUT / f'seed{seed}_raw.csv'

            if path.is_file():
                try:
                    probe = pd.read_csv(
                        path,
                        usecols=['ratio', 'mask_seed']
                    )
                    combos = set(zip(
                        probe.ratio.round(5),
                        probe.mask_seed
                    ))
                    expected = {
                        (r, m)
                        for r in RATIOS
                        for m in MASK_SEEDS
                    }

                    if combos == expected:
                        print(
                            f'[SKIP] seed {seed} completed',
                            flush=True
                        )
                        continue

                except Exception:
                    pass

            print(
                f'\n===== START SEED {seed} =====',
                flush=True
            )

            cmd = [
                sys.executable, '-u',
                str(Path(__file__).resolve()),
                '--mode', 'seed',
                '--seed', str(seed)
            ]

            with (
                OUT / f'seed{seed}.log'
            ).open('w', encoding='utf8') as log:

                proc = subprocess.Popen(
                    cmd,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    text=True,
                    bufsize=1
                )

                for line in proc.stdout:
                    print(line, end='', flush=True)
                    log.write(line)
                    log.flush()

                ret = proc.wait()

            if ret != 0:
                failures.append(seed)
                print(
                    f'[FAILED] seed {seed}',
                    flush=True
                )

        if failures:
            raise RuntimeError(
                f'Failed seeds {failures}; '
                'rerun --mode all after fixing'
            )

        make_summary()


if __name__ == '__main__':
    main()
