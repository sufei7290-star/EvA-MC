import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from scipy.stats import spearmanr
from sklearn.metrics import f1_score

from evamc import train_apava_ptb as cdc
from evamc import repair_apava_ptb as repair_exp
from evamc import protocol as official
from evamc import backbone as ad
from evamc.train_adftd_ptbxl import EvidenceResidual


def true_margin(logits, targets):
    correct = logits.gather(1, targets[:, None]).squeeze(1)
    others = logits.clone()
    others.scatter_(1, targets[:, None], -torch.inf)
    return correct - others.max(dim=1).values


def macro_f1(y, logits):
    y = np.concatenate(y)
    z = np.concatenate(logits)
    return 100 * f1_score(
        y, z.argmax(axis=1),
        average="macro", zero_division=0
    )


def main(args):
    dataset = "APAVA"
    seed = args.seed
    outdir = Path("logs/FIG2_VALIDATION_RANDOM_V2") / f"APAVA_seed{seed}"
    outdir.mkdir(parents=True, exist_ok=True)

    model, loader, device = cdc.load_backbone(
        dataset, seed, "VAL"
    )
    model.eval().requires_grad_(False)

    sample = next(iter(loader))[0].float().to(device)
    channels = sample.shape[-1]

    reference = cdc.load_repair(
        dataset, seed, channels, device
    )

    with torch.inference_mode():
        full_mask = torch.ones(
            sample.shape[0], channels,
            device=device, dtype=torch.bool
        )
        _, _, ref_logits, _ = cdc.views(
            dataset, model, reference,
            sample, sample, full_mask
        )

    module = EvidenceResidual(
        channels, ref_logits.shape[-1],
        conditioned=True, limit=0.5
    ).to(device)

    ckpt = Path(
        f"logs/CDC_EXPAND_STAGE1/APAVA/"
        f"seed{seed}/EvidenceMargin_best.pth"
    )
    module.load_state_dict(
        torch.load(ckpt, map_location=device, weights_only=True),
        strict=True
    )
    module.eval().requires_grad_(False)

    ratios = [0.1, 0.3, 0.5, 0.7]
    mask_seeds = list(range(2026, 2026 + args.masks))
    alphas = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]

    scatter_rows = []
    pooling_rows = []
    fusion_rows = []
    token_rows = []

    with torch.inference_mode():
        for ratio in ratios:
            for mask_seed in mask_seeds:
                generator = torch.Generator(device="cpu")
                generator.manual_seed(mask_seed)
                truths = []
                predictions = {
                    "OSP": [], "AllChannelsMean": []
                }
                fusion = {
                    f"{a:.1f}": [] for a in alphas
                }
                fusion["RBR(q)"] = []

                token_observed = []
                token_missing = []

                for batch in loader:
                    x = batch[0].float().to(device)
                    y = batch[1].to(device)

                    xm, mask = official.apply_test_mask(
                        x, ratio, generator
                    )

                    xr, base, repaired, _ = cdc.views(
                        dataset, model, reference,
                        x, xm, mask
                    )

                    delta = module(xm, mask, base, repaired)

                    if torch.any(
                        delta.masked_select(
                            mask.unsqueeze(1).expand_as(delta)
                        ) != 0
                    ):
                        raise RuntimeError(
                            "Observed channels were modified"
                        )

                    corrected = xr + delta

                    tokens = ad.get_channel_tokens(
                        model, xm, mask
                    )
                    observed = ad.observed_set_pool(tokens, mask)
                    unmasked = tokens.mean(dim=1)

                    temporal = model.temporal_encoder(
                        corrected
                    ).mean(dim=1)

                    q = mask.float().mean(
                        dim=1, keepdim=True
                    ).to(temporal.dtype)

                    target = repair_exp.labels_for(
                        y, dataset,
                        repaired.shape[-1], device
                    )
                    truths.append(target.cpu().numpy())

                    # Panel (b): same features, different pooling
                    z_osp = observed + q * temporal
                    z_all = unmasked + q * temporal

                    predictions["OSP"].append(
                        model.projector(z_osp).cpu().numpy()
                    )
                    predictions["AllChannelsMean"].append(
                        model.projector(z_all).cpu().numpy()
                    )

                    # Panel (c): fixed coefficients vs original RBR
                    for alpha in alphas:
                        logits = model.projector(
                            observed + alpha * temporal
                        )
                        fusion[f"{alpha:.1f}"].append(
                            logits.cpu().numpy()
                        )

                    fusion["RBR(q)"].append(
                        model.projector(z_osp).cpu().numpy()
                    )

                    if ratio == 0.5:
                        norms = tokens.norm(dim=-1)
                        token_observed.extend(
                            norms[mask].cpu().tolist()
                        )
                        token_missing.extend(
                            norms[~mask].cpu().tolist()
                        )

                        # Panel (a): MSE on missing positions only
                        missing = (~mask).unsqueeze(1)
                        mse = (
                            ((xr - x).square() * missing)
                            .sum(dim=(1, 2))
                            / (
                                missing.sum(dim=(1, 2))
                                * x.shape[1]
                            ).clamp_min(1)
                        )

                        gain = (
                            true_margin(repaired, target)
                            - true_margin(base, target)
                        )

                        for a, b in zip(
                            mse.cpu().tolist(),
                            gain.cpu().tolist()
                        ):
                            scatter_rows.append({
                                "seed": seed,
                                "mask_seed": mask_seed,
                                "mse": a,
                                "margin_gain": b
                            })

                for method, values in predictions.items():
                    pooling_rows.append({
                        "ratio": ratio,
                        "mask_seed": mask_seed,
                        "method": method,
                        "MacroF1": macro_f1(truths, values)
                    })

                for alpha, values in fusion.items():
                    fusion_rows.append({
                        "ratio": ratio,
                        "mask_seed": mask_seed,
                        "alpha": alpha,
                        "MacroF1": macro_f1(truths, values)
                    })

                if ratio == 0.5:
                    token_rows.append({
                        "mask_seed": mask_seed,
                        "observed_norm": np.mean(token_observed),
                        "missing_norm": np.mean(token_missing)
                    })

                print(
                    f"[DONE] APAVA seed={seed} "
                    f"ratio={ratio:.0%} mask={mask_seed}",
                    flush=True
                )

    scatter = pd.DataFrame(scatter_rows)
    pooling = pd.DataFrame(pooling_rows)
    fusion = pd.DataFrame(fusion_rows)
    token = pd.DataFrame(token_rows)

    scatter.to_csv(outdir / "panel_a_raw.csv", index=False)
    pooling.to_csv(outdir / "panel_b_pooling.csv", index=False)
    fusion.to_csv(outdir / "panel_c_fusion.csv", index=False)
    token.to_csv(outdir / "panel_b_token_norm.csv", index=False)

    rho, _ = spearmanr(
        scatter["mse"], scatter["margin_gain"]
    )

    bp = pooling.groupby(
        ["ratio", "method"]
    )["MacroF1"].mean().unstack()

    cp = fusion.groupby(
        ["ratio", "alpha"]
    )["MacroF1"].mean().unstack()

    fig, axes = plt.subplots(
        1, 3, figsize=(15, 4.5)
    )

    # (a)
    axes[0].scatter(
        scatter["mse"],
        scatter["margin_gain"],
        s=9, alpha=0.22
    )
    axes[0].axhline(0, linestyle="--", linewidth=1)
    axes[0].set_xlabel("Reconstruction MSE (missing channels)")
    axes[0].set_ylabel("Repair - Base margin change")
    axes[0].set_title(f"(a) Reconstruction vs Decision\nSpearman={rho:.3f}")

    # (b)
    x = np.arange(len(bp))
    w = 0.35
    axes[1].bar(
        x-w/2, bp["OSP"], w, label="OSP"
    )
    axes[1].bar(
        x+w/2, bp["AllChannelsMean"], w,
        label="Unmasked mean"
    )
    axes[1].set_xticks(x, [f"{v:.0%}" for v in bp.index])
    axes[1].set_xlabel("Missing ratio")
    axes[1].set_ylabel("VAL Macro-F1 (%)")
    axes[1].set_title("(b) Pooling under Missingness")
    axes[1].legend(fontsize=8)

    # (c)
    for ratio in [0.3, 0.5, 0.7]:
        row = cp.loc[ratio]
        axes[2].plot(
            alphas,
            [row[f"{v:.1f}"] for v in alphas],
            marker="o",
            label=f"{ratio:.0%} missing"
        )
        axes[2].axhline(
            row["RBR(q)"],
            linestyle=":", alpha=0.45
        )

    axes[2].set_xlabel("Fixed fusion coefficient")
    axes[2].set_ylabel("VAL Macro-F1 (%)")
    axes[2].set_title("(c) Fusion Sensitivity")
    axes[2].legend(fontsize=8)

    fig.tight_layout()
    fig.savefig(
        outdir / "fig2_diagnostics.png", dpi=300
    )
    fig.savefig(
        outdir / "fig2_diagnostics.pdf"
    )
    plt.close(fig)

    print("\n===== SUMMARY =====", flush=True)
    print("Spearman:", rho, flush=True)
    print("\nPooling:\n", bp, flush=True)
    print("\nFusion:\n", cp, flush=True)
    print("\nToken norm:\n", token.mean(numeric_only=True), flush=True)
    print("Saved to:", outdir, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--masks", type=int, default=1)
    main(p.parse_args())
