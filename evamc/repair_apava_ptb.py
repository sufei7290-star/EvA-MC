import argparse
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.metrics import f1_score

from models.modules.rbr import rebalance
from evamc import backbone as ad
from evamc import masking
from evamc import repair_adftd_ptbxl as rr


def seed_all(s):
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(s)


def labels_for(y, dataset, n_classes, device):
    y = ad.label_indices(y, dataset, n_classes)
    return torch.as_tensor(
        y, device=device, dtype=torch.long
    ).reshape(-1)


def forward_logits(model, dataset, xm, mask, xr, use_repair):
    if dataset == "APAVA":
        # 通道分支：只读取真实存在的通道
        with torch.no_grad():
            tokens = ad.get_channel_tokens(model, xm, mask)
            channel = ad.observed_set_pool(tokens, mask)

        # 时间分支：读取补偿后的完整时序
        temporal = model.temporal_encoder(
            xr if use_repair else xm
        ).mean(dim=1)

        z = rebalance(channel, temporal, mask)

    elif dataset == "PTB":
        q = mask.float().mean(dim=1, keepdim=True)
        # 原始有效通道特征
        with torch.no_grad():
            observed = ad.observed_set_pool(
                ad.get_channel_tokens(model, xm, mask),
                mask
            )

        if use_repair:
            full_mask = torch.ones_like(mask)

            # 此处必须保留梯度，使 Repair 能训练
            compensated = ad.observed_set_pool(
                ad.get_channel_tokens(
                    model, xr, full_mask
                ),
                full_mask
            )

            missing_fraction = 1.0 - q

            z = observed + missing_fraction * (
                compensated - observed
            )
        else:
            z = observed
    else:
        raise ValueError(dataset)

    return model.projector(z)


def apply_mask(x, ratio, seed):
    if ratio == 0:
        mask = torch.ones(
            x.shape[0], x.shape[-1],
            dtype=torch.bool, device=x.device
        )
        return x, mask

    return masking.fixed_missing(x, ratio, seed)


@torch.no_grad()
def evaluate(
    model, adapter, loader, dataset, device,
    ratios, seeds
):
    model.eval()
    adapter.eval()

    rows = []

    for ratio in ratios:
        current_seeds = seeds[:1] if ratio == 0 else seeds

        for mask_seed in current_seeds:
            ys, base_preds, repair_preds = [], [], []

            for batch in loader:
                x = batch[0].float().to(device)
                y = batch[1].to(device)

                xm, mask = apply_mask(
                    x, ratio, mask_seed
                )

                xr, _ = adapter(xm, mask)

                base_logits = forward_logits(
                    model, dataset,
                    xm, mask, xm, False
                )

                repair_logits = forward_logits(
                    model, dataset,
                    xm, mask, xr, True
                )

                target = labels_for(
                    y, dataset,
                    repair_logits.shape[-1], device
                )

                ys.append(target.cpu())
                base_preds.append(
                    base_logits.argmax(-1).cpu()
                )
                repair_preds.append(
                    repair_logits.argmax(-1).cpu()
                )

            true = torch.cat(ys).numpy()

            for name, predictions in [
                ("Base", base_preds),
                ("Repair-only", repair_preds)
            ]:
                pred = torch.cat(predictions).numpy()

                rows.append({
                    "ratio": ratio,
                    "mask_seed": mask_seed,
                    "method": name,
                    "F1": 100 * f1_score(
                        true, pred,
                        average="macro",
                        zero_division=0
                    )
                })

    return pd.DataFrame(rows)


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--dataset", choices=["APAVA", "PTB"],
        required=True
    )
    parser.add_argument(
        "--seed", type=int, default=42
    )
    parser.add_argument(
        "--epochs", type=int, default=5
    )
    parser.add_argument(
        "--lr", type=float, default=1e-3
    )
    parser.add_argument("--outdir", type=Path, default=Path("logs/REPAIR_EXPAND"))
    args = parser.parse_args(argv)

    seed_all(args.seed)

    model, train_loader, device = ad.load_model(
        args.dataset, args.seed, 0, "TRAIN"
    )

    _, val_loader, _ = ad.load_model(
        args.dataset, args.seed, 0, "VAL"
    )

    model.eval()
    model.requires_grad_(False)

    sample = next(iter(train_loader))[0]
    channels = sample.shape[-1]

    adapter = rr.ChannelRepair(channels).to(device)

    optimizer = torch.optim.AdamW(
        adapter.parameters(),
        lr=args.lr,
        weight_decay=1e-4
    )

    outdir = (
        args.outdir
        / args.dataset
        / f"seed{args.seed}"
    )
    outdir.mkdir(parents=True, exist_ok=True)

    best_path = outdir / "Repair_best.pth"
    best_score = float("-inf")

    for epoch in range(1, args.epochs + 1):
        seed_all(args.seed * 1000 + epoch)

        adapter.train()
        model.eval()

        generator = torch.Generator(device="cpu")
        generator.manual_seed(
            args.seed * 1000 + epoch
        )

        losses = []

        for batch in train_loader:
            x = batch[0].float().to(device)
            y = batch[1].to(device)

            xm, mask = masking.random_missing(
                x, generator
            )

            xr, _ = adapter(xm, mask)

            logits = forward_logits(
                model, args.dataset,
                xm, mask, xr, True
            )

            target = labels_for(
                y, args.dataset,
                logits.shape[-1], device
            )

            loss = F.cross_entropy(logits, target)

            optimizer.zero_grad(set_to_none=True)
            loss.backward()

            torch.nn.utils.clip_grad_norm_(
                adapter.parameters(), 5.0
            )
            optimizer.step()

            losses.append(loss.item())

        selection = evaluate(
            model, adapter, val_loader,
            args.dataset, device,
            ratios=[0.3, 0.5, 0.7],
            seeds=[4101, 4102, 4103]
        )

        score = selection.loc[
            selection.method == "Repair-only",
            "F1"
        ].mean()

        print(
            f"{args.dataset} seed={args.seed} "
            f"epoch={epoch} "
            f"loss={np.mean(losses):.4f} "
            f"VAL-F1={score:.2f}",
            flush=True
        )

        if score > best_score:
            best_score = score
            torch.save(
                adapter.state_dict(), best_path
            )

    adapter.load_state_dict(
        torch.load(
            best_path,
            map_location=device,
            weights_only=True
        )
    )

    curve = evaluate(
        model, adapter, val_loader,
        args.dataset, device,
        ratios=[0, 0.1, 0.3, 0.5, 0.7],
        seeds=list(range(5001, 5006))
    )

    curve.to_csv(
        outdir / "curve_val.csv", index=False
    )

    hard = evaluate(
        model, adapter, val_loader,
        args.dataset, device,
        ratios=[0.5],
        seeds=list(range(5001, 5031))
    )

    hard.to_csv(
        outdir / "hard30_val.csv", index=False
    )

    print(
        f"\n===== {args.dataset} seed={args.seed} ====="
    )

    for name in ["Base", "Repair-only"]:
        values = hard.loc[
            hard.method == name, "F1"
        ]

        print(
            f"{name}: "
            f"Mean={values.mean():.2f} "
            f"Worst={values.min():.2f} "
            f"P10={values.quantile(.1):.2f}",
            flush=True
        )


if __name__ == "__main__":
    main()
