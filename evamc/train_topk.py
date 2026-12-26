import argparse
import gc
import math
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
from evamc import repair_adftd_ptbxl as repair
from evamc import backbone as ad


def seed_all(s):
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(s)


class MCDT(nn.Module):
    """
    Dense: 所有有效通道参与依赖聚合
    TopK: 只选择最相关的 K 个有效通道
    Gate: TopK + 自适应补偿门控

    仅生成额外残差，不替代已有 Repair。
    """

    def __init__(self, channels, mode, k=3, hidden=32):
        super().__init__()

        self.mode = mode
        self.k = k
        self.channels = channels

        self.encoder = nn.Sequential(
            nn.Conv1d(1, 16, 9, stride=4, padding=4),
            nn.GELU(),
            nn.Conv1d(16, hidden, 5, stride=4, padding=2),
            nn.GELU(),
            nn.AdaptiveAvgPool1d(1),
        )

        self.channel_id = nn.Embedding(channels, hidden)
        self.query = nn.Linear(hidden, hidden)
        self.key = nn.Linear(hidden, hidden)

        # 对各目标通道独立进行轻量时间滤波
        self.temporal_filter = nn.Conv1d(
            channels, channels, 7,
            padding=3, groups=channels
        )

        with torch.no_grad():
            self.temporal_filter.weight.zero_()
            self.temporal_filter.weight[:, 0, 3] = 1.0
            self.temporal_filter.bias.zero_()

        self.scale = nn.Sequential(
            nn.Linear(hidden * 2, 64),
            nn.GELU(),
            nn.Linear(64, 1),
        )

        # 零残差初始化：开始时等价于 Repair-only
        nn.init.zeros_(self.scale[-1].weight)
        nn.init.zeros_(self.scale[-1].bias)

        self.gate = nn.Sequential(
            nn.Linear(3, 16),
            nn.GELU(),
            nn.Linear(16, 1),
        )

    def forward(self, xm, mask):
        B, T, C = xm.shape

        signals = xm.transpose(1, 2)

        h = self.encoder(
            signals.reshape(B * C, 1, T)
        ).squeeze(-1).reshape(B, C, -1)

        ids = self.channel_id(
            torch.arange(C, device=xm.device)
        )

        tokens = h + ids.unsqueeze(0)

        query = self.query(ids).unsqueeze(0)
        query = query.expand(B, -1, -1)

        key = self.key(tokens)

        scores = torch.bmm(
            query, key.transpose(1, 2)
        ) / math.sqrt(key.shape[-1])

        # 缺失通道不能作为信息来源
        scores = scores.masked_fill(
            ~mask[:, None, :], -1e4
        )

        if self.mode in ["TopK", "Gate"]:
            selected = scores.topk(
                k=min(self.k, C),
                dim=-1
            ).indices

            keep = torch.zeros_like(
                scores, dtype=torch.bool
            )
            keep.scatter_(2, selected, True)

            scores = scores.masked_fill(
                ~keep, -1e4
            )

        weights = torch.softmax(scores, dim=-1)

        # 动态加权的有效通道波形
        donor = torch.bmm(weights, signals)
        donor = self.temporal_filter(donor)

        # 目标通道对应的上下文特征
        context = torch.bmm(weights, tokens)

        target_ids = ids.unsqueeze(0).expand(
            B, -1, -1
        )

        alpha = 0.5 * torch.tanh(
            self.scale(
                torch.cat(
                    [context, target_ids], dim=-1
                )
            ).squeeze(-1)
        )

        if self.mode == "Gate":
            # 以下是可学习的置信代理特征，
            # 并非已经校准的真实修复可靠性。
            concentration = weights.max(dim=-1).values

            entropy = -(
                weights *
                weights.clamp_min(1e-8).log()
            ).sum(dim=-1)

            observed = mask.sum(dim=1).float()

            normalized_entropy = entropy / (
                observed.clamp_min(2).log()[:, None]
            )

            confidence = 1.0 - normalized_entropy

            coverage = mask.float().mean(
                dim=1, keepdim=True
            ).expand(B, C)

            gate_input = torch.stack(
                [concentration, confidence, coverage],
                dim=-1
            )

            gate = torch.sigmoid(
                self.gate(gate_input).squeeze(-1)
            )

            alpha = alpha * gate

        residual = alpha.unsqueeze(-1) * donor

        # 只修改缺失通道，真实观测通道保持不变
        missing = (~mask).unsqueeze(-1).to(xm.dtype)

        return (missing * residual).transpose(1, 2)


def classify(dataset, model, xm, mask, xr):
    temporal = model.temporal_encoder(
        xr
    ).mean(dim=1)

    if dataset == "ADFTD":
        with torch.no_grad():
            tokens = ad.get_channel_tokens(
                model, xm, mask
            )
            channel = ad.observed_set_pool(tokens, mask)

        z = rebalance(channel, temporal, mask)
    else:
        # PTB-XL 只有时间分支，不乘 q
        z = temporal

    return model.projector(z)


def apply_mask(x, ratio, mask_seed):
    if ratio == 0:
        mask = torch.ones(
            x.shape[0], x.shape[-1],
            dtype=torch.bool, device=x.device
        )
        return x, mask

    return masking.fixed_missing(x, ratio, mask_seed)


def get_repaired_input(reference, xm, mask):
    with torch.no_grad():
        xr, _ = reference.repair(xm, mask)
    return xr


@torch.no_grad()
def evaluate(
    dataset, model, reference, module,
    loader, device, ratios, mask_seeds,
    include_baselines=True,
):
    model.eval()
    reference.eval()
    module.eval()

    records = []

    for ratio in ratios:
        seeds = (
            mask_seeds[:1]
            if ratio == 0 else mask_seeds
        )

        for ms in seeds:
            ys = []
            predictions = {"Candidate": []}

            if include_baselines:
                predictions["Base"] = []
                predictions["Repair-only"] = []

            for batch in loader:
                x = batch[0].float().to(device)
                y = batch[1].to(device)

                xm, mask = apply_mask(x, ratio, ms)

                xr = get_repaired_input(
                    reference, xm, mask
                )

                delta = module(xm, mask)

                candidate_logits = classify(
                    dataset, model, xm, mask,
                    xr + delta
                )

                target = masking.get_labels(
                    dataset, y,
                    candidate_logits.shape[-1]
                )

                ys.append(target.cpu())
                predictions["Candidate"].append(
                    candidate_logits.argmax(-1).cpu()
                )

                if include_baselines:
                    _, base_logits = masking.get_base(
                        dataset, model, xm, mask
                    )

                    reference_logits = classify(
                        dataset, model, xm, mask, xr
                    )

                    predictions["Base"].append(
                        base_logits.argmax(-1).cpu()
                    )
                    predictions["Repair-only"].append(
                        reference_logits.argmax(-1).cpu()
                    )

            y_true = torch.cat(ys).numpy()

            for name, pred_list in predictions.items():
                y_pred = torch.cat(pred_list).numpy()

                records.append({
                    "ratio": ratio,
                    "mask_seed": ms,
                    "method": name,
                    "F1": 100 * f1_score(
                        y_true, y_pred,
                        average="macro",
                        zero_division=0,
                    ),
                })

    return pd.DataFrame(records)


def train(args):
    seed_all(args.seed)

    backbone, train_loader, device = masking.load(
        args.dataset, args.seed, "TRAIN"
    )

    unused_model, val_loader, _ = masking.load(
        args.dataset, args.seed, "VAL"
    )
    del unused_model
    gc.collect()

    backbone.eval()
    backbone.requires_grad_(False)

    x = next(iter(train_loader))[0].float().to(device)
    mask = torch.ones(
        x.shape[0], x.shape[-1],
        dtype=torch.bool, device=device
    )

    with torch.no_grad():
        z, logits = masking.get_base(
            args.dataset, backbone, x, mask
        )

    reference = repair.RepairClassifier(
        channels=x.shape[-1],
        dim=z.shape[-1],
        classes=logits.shape[-1],
        variant="Repair",
    ).to(device)

    ref_path = (
        Path("logs/REPAIR_ONLY_INDEPENDENT")
        / args.dataset
        / f"seed{args.seed}"
        / "Repair_best.pth"
    )

    if not ref_path.exists():
        raise FileNotFoundError(ref_path)

    reference.load_state_dict(
        torch.load(
            ref_path,
            map_location=device,
            weights_only=True
        )
    )

    reference.eval()
    reference.requires_grad_(False)

    module = MCDT(
        channels=x.shape[-1],
        mode=args.variant,
        k=args.topk,
    ).to(device)

    optimizer = torch.optim.AdamW(
        module.parameters(),
        lr=args.lr,
        weight_decay=1e-4
    )

    outdir = (
        Path("logs/MCDT_STAGE1")
        / args.dataset
        / f"seed{args.seed}"
    )
    outdir.mkdir(parents=True, exist_ok=True)

    best_path = outdir / f"{args.variant}_best.pth"
    best_score = float("-inf")

    for epoch in range(1, args.epochs + 1):
        seed_all(args.seed * 1000 + epoch)

        module.train()
        backbone.eval()
        reference.eval()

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

            xr = get_repaired_input(
                reference, xm, mask
            )

            delta = module(xm, mask)

            logits = classify(
                args.dataset, backbone,
                xm, mask, xr + delta
            )

            target = masking.get_labels(
                args.dataset, y,
                logits.shape[-1]
            )

            loss = F.cross_entropy(logits, target)

            optimizer.zero_grad(set_to_none=True)
            loss.backward()

            nn.utils.clip_grad_norm_(
                module.parameters(), 5.0
            )
            optimizer.step()

            losses.append(float(loss.item()))

        selection = evaluate(
            args.dataset,
            backbone,
            reference,
            module,
            val_loader,
            device,
            ratios=[0.3, 0.5, 0.7],
            mask_seeds=[4101, 4102, 4103],
            include_baselines=False,
        )

        score = selection.F1.mean()

        print(
            f"{args.dataset} seed={args.seed} "
            f"{args.variant} epoch={epoch} "
            f"loss={np.mean(losses):.4f} "
            f"VAL-F1={score:.2f}",
            flush=True
        )

        if score > best_score:
            best_score = score
            torch.save(
                module.state_dict(), best_path
            )

    module.load_state_dict(
        torch.load(
            best_path,
            map_location=device,
            weights_only=True
        )
    )

    curve = evaluate(
        args.dataset,
        backbone,
        reference,
        module,
        val_loader,
        device,
        ratios=[0, 0.1, 0.3, 0.5, 0.7],
        mask_seeds=list(range(5001, 5006)),
    )

    curve.to_csv(
        outdir / f"{args.variant}_curve_val.csv",
        index=False
    )

    hard = evaluate(
        args.dataset,
        backbone,
        reference,
        module,
        val_loader,
        device,
        ratios=[0.5],
        mask_seeds=list(range(5001, 5031)),
    )

    hard.to_csv(
        outdir / f"{args.variant}_hard30_val.csv",
        index=False
    )

    print(
        f"\n===== {args.dataset} "
        f"seed={args.seed} {args.variant} =====",
        flush=True
    )

    for name in [
        "Base", "Repair-only", "Candidate"
    ]:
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

    del backbone, reference, module

    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def main(argv=None):
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--dataset",
        choices=["ADFTD", "PTB-XL"],
        required=True
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--variant",
        choices=["Dense", "TopK", "Gate"],
        required=True
    )
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--topk", type=int, default=3)

    args = parser.parse_args(argv)

    assert args.topk >= 1
    train(args)


if __name__ == "__main__":
    main()
