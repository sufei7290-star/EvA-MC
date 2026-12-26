import argparse
import gc
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.metrics import f1_score, recall_score

from evamc import backbone as ad
from evamc import masking
from evamc import repair_adftd_ptbxl as rr
from evamc import repair_apava_ptb as ex
from evamc.train_adftd_ptbxl import set_seed
from models.modules.dec import EvidenceResidual, margin_loss


VARIANTS = ("PlainCE", "PlainMargin", "EvidenceCE", "EvidenceMargin")


def load_backbone(dataset, seed, split):
    model, loader, device = ad.load_model(dataset, seed, 0, split)
    model.eval()
    model.requires_grad_(False)
    return model, loader, device


def load_repair(dataset, seed, channels, device):
    path = (Path("logs/REPAIR_EXPAND") / dataset / f"seed{seed}" / "Repair_best.pth")
    if not path.is_file():
        raise FileNotFoundError(f"Existing Repair checkpoint missing: {path}")
    repair = rr.ChannelRepair(channels).to(device)
    repair.load_state_dict(torch.load(path, map_location=device, weights_only=True), strict=True)
    repair.eval().requires_grad_(False)
    return repair


def views(dataset, model, repair, x, xm, mask, need_full=False):
    """Frozen reference predictions. Never expose full view at inference."""
    with torch.no_grad():
        xr, _ = repair(xm, mask)
        baseline = ex.forward_logits(model, dataset, xm, mask, xm, False)
        repaired = ex.forward_logits(model, dataset, xm, mask, xr, True)
        full = (ex.forward_logits(model, dataset, x, torch.ones_like(mask), x, False)
                if need_full else None)
    return xr, baseline, repaired, full


def candidate_logits(dataset, model, xm, mask, xr, delta):
    # IMPORTANT: no torch.no_grad here, gradients must reach EvidenceResidual
    if delta.shape != xr.shape:
        raise ValueError(f"Delta shape {tuple(delta.shape)} != input shape {tuple(xr.shape)}")
    return ex.forward_logits(model, dataset, xm, mask, xr + delta, True)


@torch.no_grad()
def evaluate(dataset, model, repair, module, loader, device, ratios, mask_seeds):
    """Matches legacy VAL setup: masking.fixed_missing uses fixed masks per batch."""
    model.eval(); repair.eval(); module.eval()
    rows = []
    for ratio in ratios:
        for ms in (mask_seeds[:1] if ratio == 0 else mask_seeds):
            truth = []
            predictions = {m: [] for m in ("Base", "Repair", "Candidate")}
            for batch in loader:
                x = batch[0].float().to(device)
                y = batch[1].to(device)
                xm, mask = ex.apply_mask(x, ratio, ms)
                xr, base, rep, _ = views(dataset, model, repair, x, xm, mask)
                delta = module(xm, mask, base, rep)
                # Positive mask means physically observed channel; never change it.
                if torch.any(delta.masked_select(mask[:, None, :]) != 0):
                    raise RuntimeError("Observed channels changed")
                logits = candidate_logits(dataset, model, xm, mask, xr, delta)
                target = ex.labels_for(y, dataset, logits.shape[-1], device)
                truth.append(target.cpu())
                for key, value in (("Base", base), ("Repair", rep), ("Candidate", logits)):
                    predictions[key].append(value.argmax(-1).cpu())
            true = torch.cat(truth).numpy()
            for method, parts in predictions.items():
                pred = torch.cat(parts).numpy()
                row = {
                    "ratio": ratio, "mask_seed": ms, "method": method,
                    "F1": 100*f1_score(true, pred, average="macro", zero_division=0),
                    "MacroRecall": 100*recall_score(true, pred, average="macro", zero_division=0),
                }
                if len(np.unique(true)) == 2:
                    v = recall_score(true, pred, labels=[0, 1], average=None, zero_division=0)
                    row.update(Recall0=100*v[0], Recall1=100*v[1],
                               PredClass0=100*np.mean(pred == 0))
                rows.append(row)
    return pd.DataFrame(rows)


def train(args):
    set_seed(args.seed)
    backbone, train_loader, device = load_backbone(args.dataset, args.seed, "TRAIN")
    unused, val_loader, _ = load_backbone(args.dataset, args.seed, "VAL")
    del unused; gc.collect()
    x = next(iter(train_loader))[0].float().to(device)
    channels = x.shape[-1]
    repair = load_repair(args.dataset, args.seed, channels, device)
    with torch.no_grad():
        _, _, rlogits, _ = views(args.dataset, backbone, repair, x, x, torch.ones(
            x.shape[0], channels, dtype=torch.bool, device=device))
    classes = rlogits.shape[-1]
    module = EvidenceResidual(channels, classes,
                              conditioned=args.variant.startswith("Evidence"),
                              limit=args.residual_limit).to(device)
    optimizer = torch.optim.AdamW(module.parameters(), lr=args.lr, weight_decay=1e-4)
    outdir = Path(args.outdir) / args.dataset / f"seed{args.seed}"
    outdir.mkdir(parents=True, exist_ok=True)
    ckpt = outdir / f"{args.variant}_best.pth"
    best = float("-inf")
    history = []
    with_margin = args.variant.endswith("Margin")

    for epoch in range(1, args.epochs + 1):
        set_seed(args.seed*1000 + epoch)
        generator = torch.Generator(device="cpu")
        generator.manual_seed(args.seed*1000 + epoch)
        backbone.eval(); repair.eval(); module.train()
        losses, margin_values, valid_values = [], [], []
        for batch in train_loader:
            x = batch[0].float().to(device)
            y = batch[1].to(device)
            xm, mask = masking.random_missing(x, generator)
            xr, base, rep, full = views(args.dataset, backbone, repair, x, xm, mask,
                                         need_full=with_margin)
            delta = module(xm, mask, base, rep)
            logits = candidate_logits(args.dataset, backbone, xm, mask, xr, delta)
            target = ex.labels_for(y, args.dataset, logits.shape[-1], device)
            loss = F.cross_entropy(logits, target)
            if with_margin:
                extra, valid = margin_loss(full, rep, logits, target)
                loss = loss + args.margin_weight*extra
                margin_values.append(float(extra.detach().item()))
                valid_values.append(valid)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            if epoch == 1 and not any(p.grad is not None and p.grad.abs().sum() > 0 for p in module.parameters()):
                raise RuntimeError("No gradient flowing into compensation network")
            torch.nn.utils.clip_grad_norm_(module.parameters(), 5.0)
            optimizer.step()
            losses.append(float(loss.detach()))
        selection = evaluate(args.dataset, backbone, repair, module, val_loader, device,
                             [0.3, 0.5, 0.7], [4101, 4102, 4103])
        score = selection.loc[selection.method == "Candidate", "F1"].mean()
        history.append({"epoch": epoch, "loss": np.mean(losses), "VAL_F1": score,
                        "margin_loss": np.mean(margin_values) if with_margin else 0,
                        "valid_fraction": np.mean(valid_values) if with_margin else 0})
        print(f"{args.dataset} seed={args.seed} {args.variant} "
              f"epoch={epoch}/{args.epochs} loss={np.mean(losses):.4f} VAL-F1={score:.2f}",
              flush=True)
        if score > best:
            best = score
            torch.save(module.state_dict(), ckpt)

    pd.DataFrame(history).to_csv(outdir / f"{args.variant}_history.csv", index=False)
    module.load_state_dict(torch.load(ckpt, map_location=device, weights_only=True))
    curve = evaluate(args.dataset, backbone, repair, module, val_loader, device,
                     [0, 0.1, 0.3, 0.5, 0.7], list(range(5001, 5006)))
    curve.to_csv(outdir / f"{args.variant}_curve_val.csv", index=False)
    hard = evaluate(args.dataset, backbone, repair, module, val_loader, device,
                    [0.5], list(range(5001, 5031)))
    hard.to_csv(outdir / f"{args.variant}_hard30_val.csv", index=False)
    for key in ("Base", "Repair", "Candidate"):
        f1 = hard.loc[hard.method == key, "F1"]
        print(f"VAL30 {key}: F1={f1.mean():.2f} Worst={f1.min():.2f} "
              f"P10={f1.quantile(.1):.2f}", flush=True)
    del backbone, repair, module
    if torch.cuda.is_available(): torch.cuda.empty_cache()


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", required=True, choices=["APAVA", "PTB"])
    p.add_argument("--variant", required=True, choices=VARIANTS)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--epochs", type=int, default=5)
    p.add_argument("--lr", type=float, default=0.001)
    p.add_argument("--margin-weight", type=float, default=0.1)
    p.add_argument("--residual-limit", type=float, default=0.5)
    p.add_argument("--outdir", default="logs/CDC_EXPAND_STAGE1")
    args = p.parse_args(argv)
    if args.epochs <= 0 or args.margin_weight < 0 or args.residual_limit <= 0:
        p.error("Invalid epochs/margin-weight/residual-limit")
    train(args)


if __name__ == "__main__":
    main()
