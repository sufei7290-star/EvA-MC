import argparse
import gc
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, f1_score, recall_score, roc_auc_score

from models.modules.dec import EvidenceResidual, evidence_logits, margin_loss
from evamc import masking
from evamc import repair_adftd_ptbxl as repair
from evamc import train_topk as mcdt


def set_seed(s):
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(s)


def build_reference(dataset, seed, device, channels, dim, classes):
    reference = repair.RepairClassifier(
        channels=channels, dim=dim, classes=classes, variant="Repair"
    ).to(device)
    ckpt = (Path("logs/REPAIR_ONLY_INDEPENDENT") / dataset
            / f"seed{seed}" / "Repair_best.pth")
    if not ckpt.is_file():
        raise FileNotFoundError(f"Missing Repair checkpoint: {ckpt}")
    reference.load_state_dict(
        torch.load(ckpt, map_location=device, weights_only=True), strict=True
    )
    reference.eval()
    reference.requires_grad_(False)
    return reference


def fixed_views(dataset, backbone, reference, x, xm, mask, full=False):
    with torch.no_grad():
        _, base = masking.get_base(dataset, backbone, xm, mask)
        xr, _ = reference.repair(xm, mask)
        rep = mcdt.classify(dataset, backbone, xm, mask, xr)
        complete = None
        if full:
            complete = mcdt.classify(dataset, backbone, x, torch.ones_like(mask), x)
    return xr, base, rep, complete


@torch.no_grad()
def evaluate(dataset, backbone, reference, module, loader, device,
             ratios, mask_seeds):
    backbone.eval()
    reference.eval()
    module.eval()
    rows = []
    for ratio in ratios:
        seeds = mask_seeds[:1] if ratio == 0 else mask_seeds
        for ms in seeds:
            labels, logits = [], {m: [] for m in ("Base", "Repair", "Candidate")}
            actual = None
            for batch in loader:
                x = batch[0].float().to(device)
                y = batch[1].to(device)
                xm, mask = mcdt.apply_mask(x, ratio, ms)
                xr, base, rep, _ = fixed_views(
                    dataset, backbone, reference, x, xm, mask
                )
                delta = module(xm, mask, base, rep)
                assert torch.count_nonzero(delta * mask[:, None, :]) == 0
                candidate = mcdt.classify(dataset, backbone, xm, mask, xr + delta)
                labels.append(masking.get_labels(dataset, y, candidate.shape[-1]).cpu())
                for key, score in (("Base", base), ("Repair", rep),
                                   ("Candidate", candidate)):
                    logits[key].append(score.cpu())
                actual = (~mask).float().mean().item()
            true = torch.cat(labels).numpy()
            for method, parts in logits.items():
                raw = torch.cat(parts).numpy()
                pred = raw.argmax(axis=1)
                row = {
                    "ratio": ratio, "actual_ratio": actual, "mask_seed": ms,
                    "method": method,
                    "F1": 100 * f1_score(true, pred, average="macro", zero_division=0),
                    "Accuracy": 100 * accuracy_score(true, pred),
                    "MacroRecall": 100 * recall_score(
                        true, pred, average="macro", zero_division=0
                    ),
                }
                if raw.shape[1] == 2:
                    rc = recall_score(true, pred, labels=[0, 1],
                                      average=None, zero_division=0)
                    row.update(Recall0=100 * rc[0], Recall1=100 * rc[1],
                               PredClass0=100 * np.mean(pred == 0),
                               TrueClass0=100 * np.mean(true == 0))
                    if len(np.unique(true)) == 2:
                        stable = raw - raw.max(axis=1, keepdims=True)
                        probs = np.exp(stable)
                        probs /= probs.sum(axis=1, keepdims=True)
                        row["AUROC"] = 100 * roc_auc_score(true, probs[:, 1])
                    else:
                        row["AUROC"] = float("nan")
                rows.append(row)
    return pd.DataFrame(rows)


def train(args):
    set_seed(args.seed)
    backbone, train_loader, device = masking.load(args.dataset, args.seed, "TRAIN")
    unused, val_loader, _ = masking.load(args.dataset, args.seed, "VAL")
    del unused
    gc.collect()
    backbone.eval()
    backbone.requires_grad_(False)
    sample = next(iter(train_loader))[0].float().to(device)
    all_mask = torch.ones(sample.shape[0], sample.shape[-1],
                          device=device, dtype=torch.bool)
    with torch.no_grad():
        z, out = masking.get_base(args.dataset, backbone, sample, all_mask)
    reference = build_reference(
        args.dataset, args.seed, device, sample.shape[-1], z.shape[-1], out.shape[-1]
    )
    conditioned = args.variant.startswith("Evidence")
    with_margin = args.variant.endswith("Margin")
    module = EvidenceResidual(sample.shape[-1], out.shape[-1],
                              conditioned=conditioned, limit=args.residual_limit).to(device)
    del sample, z, out
    optimizer = torch.optim.AdamW(module.parameters(), lr=args.lr, weight_decay=1e-4)
    outdir = Path(args.outdir) / args.dataset / f"seed{args.seed}"
    outdir.mkdir(parents=True, exist_ok=True)
    ckpt = outdir / f"{args.variant}_best.pth"
    history, best = [], float("-inf")

    for epoch in range(1, args.epochs + 1):
        set_seed(args.seed * 1000 + epoch)
        generator = torch.Generator(device="cpu")
        generator.manual_seed(args.seed * 1000 + epoch)
        module.train()
        losses, margin_values, valid_values = [], [], []
        for batch in train_loader:
            x = batch[0].float().to(device)
            y = batch[1].to(device)
            xm, mask = masking.random_missing(x, generator)
            xr, base, rep, full = fixed_views(
                args.dataset, backbone, reference, x, xm, mask, full=with_margin
            )
            delta = module(xm, mask, base, rep)
            logits = mcdt.classify(args.dataset, backbone, xm, mask, xr + delta)
            target = masking.get_labels(args.dataset, y, logits.shape[-1])
            loss = F.cross_entropy(logits, target)
            if with_margin:
                lm, valid = margin_loss(full, rep, logits, target)
                loss = loss + args.margin_weight * lm
                margin_values.append(lm.detach().item())
                valid_values.append(valid)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(module.parameters(), 5.0)
            optimizer.step()
            losses.append(loss.detach().item())

        selection = evaluate(args.dataset, backbone, reference, module,
                             val_loader, device, [0.3, 0.5, 0.7],
                             [4101, 4102, 4103])
        score = selection.loc[selection.method == "Candidate", "F1"].mean()
        history.append({"epoch": epoch, "loss": np.mean(losses),
                        "margin_loss": np.mean(margin_values) if with_margin else 0,
                        "valid_fraction": np.mean(valid_values) if with_margin else 0,
                        "VAL_F1": score})
        print(f"{args.dataset} seed={args.seed} {args.variant} epoch={epoch} "
              f"loss={np.mean(losses):.4f} VAL-F1={score:.2f}", flush=True)
        if score > best:
            best = score
            torch.save(module.state_dict(), ckpt)

    pd.DataFrame(history).to_csv(outdir / f"{args.variant}_history.csv", index=False)
    module.load_state_dict(torch.load(ckpt, map_location=device, weights_only=True))
    curve = evaluate(args.dataset, backbone, reference, module, val_loader, device,
                     [0, 0.1, 0.3, 0.5, 0.7], list(range(5001, 5006)))
    curve.to_csv(outdir / f"{args.variant}_curve_val.csv", index=False)
    hard = evaluate(args.dataset, backbone, reference, module, val_loader, device,
                    [0.5], list(range(5001, 5031)))
    hard.to_csv(outdir / f"{args.variant}_hard30_val.csv", index=False)
    for name in ("Base", "Repair", "Candidate"):
        data = hard.loc[hard.method == name]
        message = (f"VAL30 {name}: F1={data.F1.mean():.2f}, "
                   f"Worst={data.F1.min():.2f}, P10={data.F1.quantile(.1):.2f}, "
                   f"MacroRecall={data.MacroRecall.mean():.2f}")
        if "Recall0" in data.columns:
            message += (f", Recall0={data.Recall0.mean():.2f}, "
                        f"Recall1={data.Recall1.mean():.2f}, "
                        f"AUROC={data.AUROC.mean():.2f}")
        print(message, flush=True)


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", choices=["ADFTD", "PTB-XL"], required=True)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--variant", choices=["PlainCE", "PlainMargin",
                                          "EvidenceCE", "EvidenceMargin"], required=True)
    p.add_argument("--epochs", type=int, default=5)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--margin-weight", type=float, default=0.1)
    p.add_argument("--residual-limit", type=float, default=0.5)
    p.add_argument("--outdir", default="logs/CDC_EVIDENCE_STAGE1")
    args = p.parse_args(argv)
    if args.margin_weight < 0 or args.residual_limit <= 0:
        p.error("margin-weight must be >=0 and residual-limit must be >0")
    train(args)


if __name__ == "__main__":
    main()
