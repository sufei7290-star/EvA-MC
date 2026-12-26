import argparse
import gc
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from evamc import protocol as official
from evamc import train_topk as mcdt
from evamc import repair_apava_ptb as expand
from models.modules.dec import EvidenceResidual


DEFAULT_DATASETS = ["APAVA", "ADFTD", "PTB", "PTB-XL"]


def evidence_ckpt(dataset, seed, variant):
    root = ("logs/CDC_EVIDENCE_STAGE1" if dataset in ("ADFTD", "PTB-XL")
            else "logs/CDC_EXPAND_STAGE1")
    return Path(root) / dataset / f"seed{seed}" / f"{variant}_best.pth"


def load_evidence(dataset, seed, variant, model, loader, device):
    path = evidence_ckpt(dataset, seed, variant)
    if not path.is_file():
        raise FileNotFoundError(f"Missing Evidence checkpoint: {path}")
    sample = next(iter(loader))[0].float().to(device)
    with torch.no_grad():
        full = torch.ones(sample.shape[0], sample.shape[-1], dtype=torch.bool, device=device)
        if dataset in ("ADFTD", "PTB-XL"):
            from evamc import masking
            _, logits = masking.get_base(dataset, model, sample, full)
        else:
            logits = expand.forward_logits(model, dataset, sample, full, sample, False)
    module = EvidenceResidual(sample.shape[-1], logits.shape[-1],
                              conditioned=variant.startswith("Evidence")).to(device)
    module.load_state_dict(torch.load(path, map_location=device, weights_only=True), strict=True)
    module.eval().requires_grad_(False)
    return module


@torch.inference_mode()
def evaluate_seed(dataset, seed, variant, ratios, mask_seeds):
    model, loader, device = official.load_test(dataset, seed)
    model.eval().requires_grad_(False)
    reference, topk = official.build_adapters(dataset, seed, model, loader, device)
    module = load_evidence(dataset, seed, variant, model, loader, device)
    methods = list(official.METHODS[dataset]) + [variant]
    rows = []
    for ratio in ratios:
        for ms in (mask_seeds[:1] if ratio == 0 else mask_seeds):
            generator = torch.Generator(device="cpu")
            generator.manual_seed(ms)
            truths = []
            probs = {k: [] for k in methods}
            for batch in loader:
                x = batch[0].float().to(device)
                y = batch[1].to(device)
                xm, mask = official.apply_test_mask(x, ratio, generator)
                outputs = official.forward_methods(dataset, model, reference, topk, xm, mask)
                # Reuse exact official Base/Repair logits; do not change test mask or backbone.
                xr, _ = (reference.repair(xm, mask) if dataset in ("ADFTD", "PTB-XL")
                         else reference(xm, mask))
                delta = module(xm, mask, outputs["Base"], outputs["Repair"])
                if torch.any(delta.masked_select(mask[:, None, :]) != 0):
                    raise AssertionError("Evidence module changed observed channel")
                if dataset in ("ADFTD", "PTB-XL"):
                    candidate = mcdt.classify(dataset, model, xm, mask, xr + delta)
                else:
                    candidate = expand.forward_logits(model, dataset, xm, mask, xr + delta, True)
                outputs[variant] = candidate
                truth = official.get_labels(dataset, y, outputs["Base"].shape[-1], device)
                truths.append(truth.cpu().numpy())
                for method in methods:
                    probs[method].append(torch.softmax(outputs[method], -1).cpu().numpy())
            true = np.concatenate(truths)
            for method in methods:
                row = {"dataset": dataset, "seed": seed, "ratio": ratio,
                       "mask_seed": ms, "method": method}
                row.update(official.calculate_metrics(true, np.concatenate(probs[method])))
                rows.append(row)
        print(f"{dataset} seed={seed} ratio={ratio:.0%} done", flush=True)
    del model, loader, reference, topk, module
    gc.collect()
    if torch.cuda.is_available(): torch.cuda.empty_cache()
    return pd.DataFrame(rows)


def check_parity(raw, old_path, datasets):
    if not old_path.is_file():
        print(f"WARNING: prior official CSV not found: {old_path}", flush=True)
        return False
    old = pd.read_csv(old_path)
    if "MacroF1" not in old:
        raise ValueError("Old official results lack MacroF1 column")
    controls = raw.loc[raw.method.isin(["Base", "Repair", "TopK"])].copy()
    old = old.loc[old.dataset.isin(datasets) & old.method.isin(["Base", "Repair", "TopK"])].copy()
    keys = ["dataset", "seed", "ratio", "mask_seed", "method"]
    check = controls[keys + ["MacroF1"]].merge(
        old[keys + ["MacroF1"]], on=keys, suffixes=("_new", "_old"),
        how="outer", validate="one_to_one", indicator=True)
    if len(check) == 0:
        raise RuntimeError("No comparable reference rows")
    both = check["_merge"].eq("both")
    max_diff = (check.loc[both, "MacroF1_new"] - check.loc[both, "MacroF1_old"]).abs().max()
    okay = bool(both.all() and len(check) == len(old) == len(controls) and max_diff <= 1e-6)
    print(f"OFFICIAL F1 PARITY: {len(check.loc[both])}/{len(check)} matched; "
          f"max abs difference={max_diff}; verified={okay}", flush=True)
    return okay


def summary_report(outdir, datasets, seeds, ratios, variant, old_csv):
    paths = [outdir / dataset / f"seed{seed}.csv" for dataset in datasets for seed in seeds]
    missing = [str(x) for x in paths if not x.is_file()]
    if missing:
        raise FileNotFoundError("Missing completed results:\n" + "\n".join(missing))
    raw = pd.concat([pd.read_csv(p) for p in paths], ignore_index=True)
    raw.to_csv(outdir / "test_raw.csv", index=False)
    parity = check_parity(raw, old_csv, datasets)
    metrics = ["MacroF1", "Accuracy", "AUROC"]
    per_seed = raw.groupby(["dataset", "method", "ratio", "seed"], as_index=False)[metrics].mean()
    per_seed.to_csv(outdir / "test_by_trainseed.csv", index=False)
    summary = per_seed.groupby(["dataset", "method", "ratio"])[metrics].agg(["mean", "std"])
    summary.columns = [f"{name}_{stat}" for name, stat in summary.columns]
    summary = summary.reset_index()
    summary.to_csv(outdir / "test_summary.csv", index=False)
    print("\n===== FROZEN TEST SUMMARY: Macro-F1 mean±std =====", flush=True)
    for dataset in datasets:
        part = summary[summary.dataset == dataset].copy()
        part["F1"] = part.apply(lambda r: f"{r.MacroF1_mean:.2f}±{r.MacroF1_std:.2f}", axis=1)
        print(f"\n{dataset}\n" + part.pivot(index="method", columns="ratio", values="F1").to_string(), flush=True)
    if parity:
        print("\nOFFICIAL PARITY VERIFIED (legacy F1 values)", flush=True)
    else:
        print("\nWARNING: OFFICIAL PARITY NOT VERIFIED; DO NOT MERGE WITH OLD TABLE", flush=True)
    print("Files:", outdir / "test_summary.csv", flush=True)


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--datasets", nargs="+", default=DEFAULT_DATASETS, choices=DEFAULT_DATASETS)
    p.add_argument("--seeds", nargs="+", type=int, default=official.SEEDS)
    p.add_argument("--ratios", nargs="+", type=float, default=official.RATIOS)
    p.add_argument("--mask-seeds", nargs="+", type=int, default=official.MASK_SEEDS)
    p.add_argument("--variant", default="EvidenceMargin", choices=["EvidenceMargin", "PlainCE", "EvidenceCE", "PlainMargin"])
    p.add_argument("--outdir", default="logs/CDC_FOUR_FINAL")
    p.add_argument("--old-csv", default="logs/FINAL_TEST_FROZEN_V1/test_raw.csv")
    args = p.parse_args(argv)
    outdir = Path(args.outdir)
    # Preflight all evidence checkpoints before touching TEST data
    missing = [str(evidence_ckpt(d, s, args.variant)) for d in args.datasets for s in args.seeds
               if not evidence_ckpt(d, s, args.variant).is_file()]
    if missing:
        raise FileNotFoundError("Train the missing evidence checkpoints first:\n" + "\n".join(missing))
    outdir.mkdir(parents=True, exist_ok=True)
    for dataset in args.datasets:
        (outdir / dataset).mkdir(parents=True, exist_ok=True)
        for seed in args.seeds:
            path = outdir / dataset / f"seed{seed}.csv"
            if path.is_file():
                present = pd.read_csv(path, nrows=1)
                if "method" not in present.columns or args.variant not in pd.read_csv(path, usecols=["method"])["method"].unique():
                    raise ValueError("Existing results for different method; use a new --outdir")
                print("SKIP", path, flush=True)
                continue
            print(f"START TEST {dataset} seed={seed}", flush=True)
            df = evaluate_seed(dataset, seed, args.variant, args.ratios, args.mask_seeds)
            tmp = path.with_suffix(".tmp")
            df.to_csv(tmp, index=False)
            tmp.replace(path)
    summary_report(outdir, args.datasets, args.seeds, args.ratios,
                   args.variant, Path(args.old_csv))


if __name__ == "__main__":
    main()
