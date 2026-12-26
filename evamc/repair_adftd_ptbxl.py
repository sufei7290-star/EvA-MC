import argparse
import gc
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import f1_score

from models.modules.rbr import rebalance
from evamc import masking
from evamc import backbone as ad


def set_seed(s):
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(s)


class ChannelRepair(nn.Module):
    """根据有效通道及掩码预测缺失通道，只替换缺失位置。"""

    def __init__(self, channels, hidden=64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(channels * 2, hidden, 1),
            nn.GELU(),
            nn.Conv1d(hidden, hidden, 9, padding=4),
            nn.GELU(),
            nn.Conv1d(hidden, channels, 1),
        )

        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, x, mask):
        b, t, c = x.shape

        availability = mask[:, :, None].to(
            x.dtype
        ).expand(b, c, t)

        inp = torch.cat(
            [x.transpose(1, 2), availability],
            dim=1
        )

        predicted = self.net(inp).transpose(1, 2)

        missing = (~mask)[:, None, :].to(x.dtype)

        repaired = x + missing * predicted
        return repaired, predicted


class RepairClassifier(nn.Module):
    def __init__(
        self, channels, dim, classes,
        variant
    ):
        super().__init__()
        self.variant = variant

        self.head = nn.Linear(dim, classes)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

        self.repair = (
            ChannelRepair(channels)
            if variant == "Repair" else None
        )

    def forward(self, dataset, backbone, xm, mask):
        # 已验证的原始特征接口。该函数只用于基准分支。
        base_z, base_logits = masking.get_base(
            dataset, backbone, xm, mask
        )

        predicted = None

        if self.repair is None:
            z = base_z
            logits = base_logits

        else:
            xr, predicted = self.repair(xm, mask)

            # 冻结 TeCh 的权重，但时间编码器的
            # 前向传播不能放在 no_grad 内。
            temporal = backbone.temporal_encoder(
                xr
            ).mean(dim=1)

            if dataset == "ADFTD":
                # 只有真实有效通道参与通道分支。
                with torch.no_grad():
                    tokens = ad.get_channel_tokens(
                        backbone, xm, mask
                    )
                    channel = ad.observed_set_pool(
                        tokens, mask
                    )

                z = rebalance(channel, temporal, mask)

            else:
                # PTB-XL：单时间分支，不做 q 缩放。
                z = temporal

            logits = backbone.projector(z)

        missing_fraction = (
            1.0 - mask.float().mean(
                dim=1, keepdim=True
            )
        )

        adjusted = logits

        return adjusted, base_logits, predicted


@torch.no_grad()
def evaluate(
    dataset, backbone, adapter,
    loader, device, mask_seeds
):
    backbone.eval()
    adapter.eval()
    records = []

    for ms in mask_seeds:
        yy, bb, pp = [], [], []

        for batch in loader:
            x = batch[0].float().to(device)
            y = batch[1].to(device)

            xm, mask = masking.fixed_missing(
                x, 0.5, ms
            )

            new_logits, base_logits, _ = adapter(
                dataset, backbone, xm, mask
            )

            target = masking.get_labels(
                dataset, y, base_logits.shape[-1]
            )

            yy.append(target.cpu())
            bb.append(
                base_logits.argmax(-1).cpu()
            )
            pp.append(
                new_logits.argmax(-1).cpu()
            )

        ytrue = torch.cat(yy).numpy()

        for name, pred in [
            ("Base", torch.cat(bb).numpy()),
            ("Adjusted", torch.cat(pp).numpy()),
        ]:
            records.append({
                "mask_seed": ms,
                "method": name,
                "F1": 100 * f1_score(
                    ytrue, pred,
                    average="macro",
                    zero_division=0,
                ),
            })

    return pd.DataFrame(records)


def run(dataset, seed, variant, epochs, lr, recon_weight, output_root="logs/REPAIR_ONLY_INDEPENDENT"):
    set_seed(seed)

    backbone, train_loader, device = masking.load(
        dataset, seed, "TRAIN"
    )

    other_model, val_loader, _ = masking.load(
        dataset, seed, "VAL"
    )
    del other_model
    gc.collect()

    backbone.eval()
    backbone.requires_grad_(False)

    sample = next(iter(train_loader))
    x = sample[0].float().to(device)
    mask = torch.ones(
        x.shape[0], x.shape[-1],
        dtype=torch.bool, device=device
    )

    z, logits = masking.get_base(
        dataset, backbone, x, mask
    )

    adapter = RepairClassifier(
        channels=x.shape[-1],
        dim=z.shape[-1],
        classes=logits.shape[-1],
        variant=variant,
    ).to(device)

    del x, z, logits

    optim = torch.optim.AdamW(
        adapter.parameters(),
        lr=lr,
        weight_decay=1e-4
    )

    outdir = (
        Path(output_root)
        / dataset
        / f"seed{seed}"
    )
    outdir.mkdir(
        parents=True, exist_ok=True
    )

    checkpoint = outdir / f"{variant}_best.pth"
    best = float("-inf")

    for epoch in range(1, epochs + 1):
        # 确保两种版本每个 epoch 使用一致的数据顺序。
        set_seed(seed * 1000 + epoch)

        backbone.eval()
        adapter.train()

        g = torch.Generator(device="cpu")
        g.manual_seed(seed * 1000 + epoch)

        total_loss = []

        for batch in train_loader:
            x = batch[0].float().to(device)
            y = batch[1].to(device)

            xm, mask = masking.random_missing(x, g)

            new_logits, base_logits, predicted = adapter(
                dataset, backbone, xm, mask
            )

            target = masking.get_labels(
                dataset, y, base_logits.shape[-1]
            )

            cls_loss = F.cross_entropy(
                new_logits, target
            )

            loss = cls_loss

            if predicted is not None:
                missing = (~mask)[:, None, :].expand_as(x)

                rec_loss = F.smooth_l1_loss(
                    predicted[missing],
                    x[missing],
                )
                loss = loss + recon_weight * rec_loss

            optim.zero_grad(set_to_none=True)
            loss.backward()

            nn.utils.clip_grad_norm_(
                adapter.parameters(), 5.0
            )
            optim.step()

            total_loss.append(loss.item())

        # 用固定的一组 VAL 掩码选择 checkpoint。
        selection = evaluate(
            dataset, backbone, adapter,
            val_loader, device,
            range(4101, 4107)
        )

        score = selection[
            selection.method == "Adjusted"
        ].F1.mean()

        print(
            f"{dataset} seed={seed} {variant} "
            f"epoch={epoch} "
            f"loss={np.mean(total_loss):.4f} "
            f"VAL-F1={score:.2f}",
            flush=True,
        )

        if score > best:
            best = score
            torch.save(
                adapter.state_dict(),
                checkpoint
            )

    adapter.load_state_dict(
        torch.load(
            checkpoint,
            map_location=device,
            weights_only=True
        )
    )

    # 另一批未参与 checkpoint 选择的 VAL 掩码。
    result = evaluate(
        dataset, backbone, adapter,
        val_loader, device,
        range(5001, 5031)
    )

    result["dataset"] = dataset
    result["seed"] = seed
    result["variant"] = variant

    result.to_csv(
        outdir / f"{variant}_val30.csv",
        index=False
    )

    print(
        f"\n===== {dataset} {variant} VAL30 =====",
        flush=True
    )

    for method in ["Base", "Adjusted"]:
        f1 = result[
            result.method == method
        ].F1

        print(
            f"{method}: "
            f"mean={f1.mean():.2f} "
            f"worst={f1.min():.2f} "
            f"P10={f1.quantile(.1):.2f} "
            f"std={f1.std():.2f}",
            flush=True
        )


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--dataset",
        choices=["ADFTD", "PTB-XL"],
        required=True
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument(
        "--recon-weight",
        type=float,
        default=0.05
    )
    parser.add_argument(
        "--variant",
        choices=["Head", "Repair", "both"],
        default="both"
    )
    parser.add_argument("--outdir", type=Path, default=Path("logs/REPAIR_ONLY_INDEPENDENT"))
    args = parser.parse_args(argv)

    variants = (
        ["Head", "Repair"]
        if args.variant == "both"
        else [args.variant]
    )

    for variant in variants:
        run(
            args.dataset,
            args.seed,
            variant,
            args.epochs,
            args.lr,
            args.recon_weight,
            output_root=args.outdir,
        )


if __name__ == "__main__":
    main()
