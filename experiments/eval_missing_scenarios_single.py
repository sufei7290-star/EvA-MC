"""Fixed / Important whole-channel missing TEST for frozen CDC."""
import argparse
import gc
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from evamc import evaluate as cdc
from evamc import protocol as official
from evamc import backbone as ad
from evamc import masking as old
from evamc import repair_apava_ptb as expand

DATASETS = ("APAVA", "ADFTD", "PTB", "PTB-XL")
SEEDS = (42, 43, 44, 45, 46)
RATIOS = (0.3, 0.5, 0.7)
FIXED_MASK_SEEDS = (6201, 6202, 6203, 6204, 6205)
METRICS = ("MacroF1", "Accuracy", "AUROC")


def immutable_json(path, obj):
    text = json.dumps(
        obj, sort_keys=True, ensure_ascii=False, indent=2
    ) + "\n"
    if path.exists():
        if path.read_text(encoding="utf-8") != text:
            raise RuntimeError(
                f"Frozen protocol differs: {path}; use a new folder"
            )
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)


def load_val(dataset, seed):
    if dataset in ("ADFTD", "PTB-XL"):
        model, loader, device = old.load(dataset, seed, "VAL")
        loader = DataLoader(
            loader.dataset,
            batch_size=loader.batch_size,
            shuffle=False,
            drop_last=False,
            num_workers=0,
            collate_fn=loader.collate_fn,
        )
    else:
        model, loader, device = ad.load_model(
            dataset, seed, 0, "VAL"
        )
    model.eval().requires_grad_(False)
    return model, loader, device


@torch.inference_mode()
def val_f1(dataset, model, loader, device, removed=None):
    yy, pp = [], []
    for batch in loader:
        x = batch[0].float().to(device)
        y = batch[1].to(device)

        mask = torch.ones(
            x.shape[0], x.shape[-1],
            dtype=torch.bool, device=device
        )
        if removed is not None:
            mask[:, removed] = False

        xm = x * mask[:, None, :].to(x.dtype)

        if dataset in ("ADFTD", "PTB-XL"):
            _, logits = old.get_base(
                dataset, model, xm, mask
            )
        else:
            logits = expand.forward_logits(
                model, dataset, xm, mask, xm, False
            )

        labels = official.get_labels(
            dataset, y, logits.shape[-1], device
        )
        yy.append(labels.cpu().numpy())
        pp.append(
            torch.softmax(logits, -1).cpu().numpy()
        )

    return official.calculate_metrics(
        np.concatenate(yy),
        np.concatenate(pp)
    )["MacroF1"]


def rank_channels(dataset, seeds, outdir):
    path = outdir / "rankings" / f"{dataset}.json"

    if path.exists():
        payload = json.loads(
            path.read_text(encoding="utf-8")
        )
        if (
            payload.get("dataset") != dataset
            or payload.get("val_seeds") != list(seeds)
        ):
            raise RuntimeError(
                f"Frozen channel rank differs: {path}"
            )
        print(f"SKIP VAL RANK: {path}", flush=True)
        return payload["rank"]

    records, channels = [], None

    for seed in seeds:
        print(
            f"VAL RANK {dataset} seed={seed}",
            flush=True
        )
        model, loader, device = load_val(
            dataset, seed
        )
        c = next(iter(loader))[0].shape[-1]

        if channels is not None and c != channels:
            raise RuntimeError(
                "Inconsistent channel count"
            )
        channels = c

        full = val_f1(
            dataset, model, loader, device
        )

        for channel in range(c):
            drop = full - val_f1(
                dataset, model, loader,
                device, channel
            )
            records.append({
                "seed": seed,
                "channel": channel,
                "f1_drop": drop,
            })

        del model, loader
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    scores = pd.DataFrame(records)
    mean = scores.groupby("channel").f1_drop.mean().to_dict()
    rank = sorted(
        range(channels),
        key=lambda c: (-mean[c], c)
    )

    immutable_json(path, {
        "dataset": dataset,
        "val_seeds": list(seeds),
        "channels": channels,
        "rank": rank,
        "criterion": "VAL TeCh Base single-channel removal MacroF1 loss",
        "not_clinical_importance": True,
    })

    scores.to_csv(
        path.with_suffix(".csv"), index=False
    )
    print(
        f"VAL RANK SAVED: {dataset} {rank}",
        flush=True
    )
    return rank


def mask_policy(mode, rank):
    def apply(x, ratio, generator):
        b, _, c = x.shape
        k = (
            0 if ratio == 0
            else max(
                1, min(
                    c - 1,
                    int(ratio * c + 0.5)
                )
            )
        )

        if mode == "fixed":
            missing = np.random.default_rng(
                generator.initial_seed()
            ).permutation(c)[:k]
        else:
            if rank is None or sorted(rank) != list(range(c)):
                raise ValueError(
                    "Missing or invalid VAL ranking"
                )
            missing = rank[:k]

        mask = torch.ones(
            (b, c),
            dtype=torch.bool,
            device=x.device
        )
        mask[:, list(missing)] = False

        return (
            x * mask[:, None, :].to(x.dtype),
            mask
        )

    return apply


def parity_check(prior=None):
    """Compare with a reference CSV only when the caller supplies one."""
    if prior is None:
        print("No --reference-csv supplied. Skipping the optional random-test comparison.", flush=True)
        return
    prior = Path(prior)
    if not prior.is_file():
        raise FileNotFoundError(
            f"Missing requested reference CSV: {prior}"
        )

    df = cdc.evaluate_seed(
        "APAVA", 42, "EvidenceMargin",
        [0.3], [2026]
    )
    old_df = pd.read_csv(prior)

    keys = [
        "dataset", "seed",
        "ratio", "mask_seed", "method"
    ]
    merged = df.merge(
        old_df, on=keys,
        suffixes=("_now", "_old"),
        how="left",
        validate="one_to_one"
    )

    if (
        len(merged) != len(df)
        or merged.MacroF1_old.isna().any()
    ):
        raise RuntimeError(
            "OFFICIAL PARITY FAILED: missing reference rows"
        )

    for metric in METRICS:
        a = merged[f"{metric}_now"]
        b = merged[f"{metric}_old"]
        if (
            (a.isna() != b.isna()).any()
            or ((a - b).abs().dropna() > 1e-5).any()
        ):
            raise RuntimeError(
                f"OFFICIAL PARITY FAILED: {metric}"
            )

    print(
        f"OFFICIAL RANDOM TEST PARITY PASSED ({len(df)} rows)",
        flush=True
    )


def evaluate_mode(
    dataset, seed, mode,
    ratios, mask_seeds,
    rank, outdir
):
    path = (
        outdir / dataset /
        f"seed{seed}_{mode}.csv"
    )

    if path.exists():
        df = pd.read_csv(path)
        if (
            set(df["ratio"].round(8)) != set(ratios)
            or set(df.mask_seed) != set(mask_seeds)
            or not df["mode"].eq(mode).all()
            or "EvidenceMargin" not in set(df.method)
        ):
            raise RuntimeError(
                f"Different TEST protocol: {path}"
            )
        print(f"SKIP {path}", flush=True)
        return

    original = official.apply_test_mask
    official.apply_test_mask = mask_policy(
        mode, rank
    )

    try:
        df = cdc.evaluate_seed(
            dataset, seed,
            "EvidenceMargin",
            ratios, mask_seeds
        )
    finally:
        official.apply_test_mask = original

    df["mode"] = mode
    path.parent.mkdir(
        parents=True, exist_ok=True
    )

    tmp = path.with_suffix(".tmp")
    df.to_csv(tmp, index=False)
    tmp.replace(path)

    print(
        f"SAVED {path} ({len(df)} rows)",
        flush=True
    )


def make_summary(
    outdir, datasets, seeds,
    ratios, fixed_seeds
):
    files = [
        outdir / d / f"seed{s}_{mode}.csv"
        for d in datasets
        for s in seeds
        for mode in ("fixed", "important")
    ]

    absent = [
        str(p) for p in files
        if not p.exists()
    ]
    if absent:
        raise RuntimeError(
            "Incomplete TEST:\n"
            + "\n".join(absent[:20])
        )

    raw = pd.concat(
        [pd.read_csv(p) for p in files],
        ignore_index=True
    )
    raw.to_csv(
        outdir / "test_raw.csv",
        index=False
    )

    by_seed = raw.groupby(
        ["dataset", "mode", "ratio", "method", "seed"],
        as_index=False
    )[list(METRICS)].mean()

    by_seed.to_csv(
        outdir / "test_by_trainseed.csv",
        index=False
    )

    summary = by_seed.groupby(
        ["dataset", "mode", "ratio", "method"]
    )[list(METRICS)].agg(["mean", "std"])

    summary.columns = [
        f"{metric}_{stat}"
        for metric, stat in summary.columns
    ]
    summary = summary.reset_index()

    summary.to_csv(
        outdir / "test_summary.csv",
        index=False
    )

    wide = summary.pivot(
        index=["dataset", "ratio", "method"],
        columns="mode",
        values="MacroF1_mean"
    ).reset_index()

    wide.to_csv(
        outdir / "paper_macro_f1_table.csv",
        index=False
    )

    print(
        "\n===== FINAL MacroF1 mean across model seeds =====",
        flush=True
    )
    print(
        wide.to_string(index=False),
        flush=True
    )
    print(
        f"Result directory: {outdir}",
        flush=True
    )


def main():
    p = argparse.ArgumentParser(
        description=__doc__
    )
    p.add_argument(
        "--phase",
        choices=["smoke", "full"],
        default="smoke"
    )
    p.add_argument("--reference-csv", type=Path,
                   help="Optional APAVA random-test CSV for the historical comparison.")
    args = p.parse_args()

    parity_check(args.reference_csv)

    if args.phase == "smoke":
        datasets = ["APAVA"]
        seeds = [42]
        ratios = [0.5]
        fixed_seeds = [6201]
        outdir = Path(
            "logs/CDC_MISSING_SCENARIOS_SINGLE_SMOKE"
        )
    else:
        datasets = list(DATASETS)
        seeds = list(SEEDS)
        ratios = list(RATIOS)
        fixed_seeds = list(FIXED_MASK_SEEDS)
        outdir = Path(
            "logs/CDC_MISSING_SCENARIOS_SINGLE_V1"
        )

    immutable_json(
        outdir / "protocol.json",
        {
            "phase": args.phase,
            "datasets": datasets,
            "seeds": seeds,
            "ratios": ratios,
            "fixed_mask_seeds": fixed_seeds,
            "variant": "EvidenceMargin",
            "ranking_split": "VAL",
        }
    )

    ranks = {
        d: rank_channels(d, seeds, outdir)
        for d in datasets
    }

    for d in datasets:
        for seed in seeds:
            evaluate_mode(
                d, seed, "fixed",
                ratios, fixed_seeds,
                None, outdir
            )
            evaluate_mode(
                d, seed, "important",
                ratios, [0],
                ranks[d], outdir
            )

    make_summary(
        outdir, datasets, seeds,
        ratios, fixed_seeds
    )

    print(
        "ALL SCENARIO TESTS FINISHED",
        flush=True
    )


if __name__ == "__main__":
    main()
