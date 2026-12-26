"""TEST-only 10% Fixed/Important evaluation. No training."""
import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

DATASETS = ("APAVA", "ADFTD", "PTB", "PTB-XL")
SUPPORTED_RATIOS = ((0.3, 0.5, 0.7), (0.1, 0.3, 0.5, 0.7))
MODELS = ("TimesNet", "ModernTCN", "MedGNN", "Medformer", "MambaSL")
SEEDS = (42, 43, 44, 45, 46)
FIXED_SEEDS = (6201, 6202, 6203, 6204, 6205)
METRICS = ("MacroF1", "Accuracy", "AUROC")

OLD_EXT = Path("logs/CDC_EXTERNAL_RETRAIN_V1")
OLD_PAIR = Path("logs/CDC_MISSING_SCENARIOS_SINGLE_V1")

NEW_EXT = Path("logs/CDC_EXTERNAL_10PCT_V1")
NEW_PAIR = Path("logs/CDC_MISSING_SCENARIOS_SINGLE_10PCT_V1")
SUMMARY = Path("logs/EvA_MC_FIXED_IMPORTANT_10PCT_V1")


def old_files():
    paths = []
    for d in DATASETS:
        paths.append(OLD_PAIR / "rankings" / f"{d}.json")
        for s in SEEDS:
            for mode in ("fixed", "important"):
                paths.append(OLD_PAIR / d / f"seed{s}_{mode}.csv")
            for m in MODELS:
                root = OLD_EXT / m / d / f"seed{s}"
                paths.extend([
                    root / "best.pth",
                    root / "fixed.csv",
                    root / "important.csv",
                ])
    return paths


def preflight():
    from experiments import external_baseline_scenarios as ext
    from experiments import eval_missing_scenarios_single as pair

    files = old_files()
    missing = [str(p) for p in files if not p.is_file()]
    if missing:
        raise FileNotFoundError(
            "Missing original files:\n" + "\n".join(missing[:30])
        )

    if tuple(ext.RATIOS) not in SUPPORTED_RATIOS:
        raise RuntimeError("External evaluator version differs")
    if tuple(pair.RATIOS) != (0.3, 0.5, 0.7):
        raise RuntimeError("Paired evaluator version differs")

    for d in DATASETS:
        p = OLD_PAIR / "rankings" / f"{d}.json"
        obj = json.loads(p.read_text())
        if obj["dataset"] != d or obj["val_seeds"] != list(SEEDS):
            raise RuntimeError(f"Invalid frozen ranking: {d}")
        ext.read_rank(OLD_PAIR, d, obj["channels"])

    print("PREFLIGHT PASSED", flush=True)
    print("External checkpoints: 100/100", flush=True)
    print("Original scenario CSVs: 240/240", flush=True)
    print("VAL rankings: 4/4", flush=True)

    return {
        str(p): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in files if p.suffix == ".csv"
    }


def run_paired(reference_csv=None):
    from experiments import eval_missing_scenarios_single as p

    print("\n===== TECH + EVA-MC 10% TEST =====", flush=True)
    p.parity_check(reference_csv)

    p.immutable_json(
        NEW_PAIR / "protocol.json",
        {
            "phase": "10pct_only",
            "datasets": list(DATASETS),
            "seeds": list(SEEDS),
            "ratios": [0.1],
            "fixed_mask_seeds": list(FIXED_SEEDS),
            "important_mask_seeds": [0],
            "variant": "EvidenceMargin",
            "ranking_split": "VAL",
            "ranking_root": str(OLD_PAIR / "rankings"),
        },
    )

    for d in DATASETS:
        obj = json.loads(
            (OLD_PAIR / "rankings" / f"{d}.json").read_text()
        )
        rank = obj["rank"]

        for s in SEEDS:
            print(f"\n[PAIRED] {d} seed={s}", flush=True)

            p.evaluate_mode(
                d, s, "fixed",
                [0.1], list(FIXED_SEEDS),
                None, NEW_PAIR,
            )

            p.evaluate_mode(
                d, s, "important",
                [0.1], [0],
                rank, NEW_PAIR,
            )

    p.make_summary(
        NEW_PAIR, list(DATASETS), list(SEEDS),
        [0.1], list(FIXED_SEEDS),
    )

    print("TECH + EVA-MC TEST FINISHED", flush=True)


def run_external_one(model, dataset, seed):
    from experiments import external_baseline_scenarios as e

    if tuple(e.RATIOS) not in SUPPORTED_RATIOS:
        raise RuntimeError("Unexpected external evaluator version")

    # Each worker handles one model and writes new results separately.
    args = argparse.Namespace(
        model=model,
        dataset=dataset,
        seed=seed,
        batch_size=32,
        outdir=NEW_EXT,
        checkpoint_root=OLD_EXT,
        reference_root=OLD_PAIR,
        vendor_root=Path.home() / "sf" / "CDC_Baselines_Sources",
    )

    e.seed_all(seed)

    loader, device, shape = e.load_tech_split(
        dataset, seed, "TEST", args.batch_size
    )

    original_ratios = e.RATIOS
    try:
        e.RATIOS = (0.1,)
        e.testing(args, loader, device, shape)
    finally:
        e.RATIOS = original_ratios

    print(
        f"EXTERNAL FINISHED {model} {dataset} seed={seed}",
        flush=True,
    )


def summarize():
    frames = []

    for d in DATASETS:
        for s in SEEDS:
            for mode in ("fixed", "important"):
                path = NEW_PAIR / d / f"seed{s}_{mode}.csv"
                if not path.is_file():
                    raise FileNotFoundError(path)

                df = pd.read_csv(path)
                df = df[
                    df.method.isin(["Base", "EvidenceMargin"])
                ].copy()
                df["method"] = df.method.replace({
                    "Base": "TeCh",
                    "EvidenceMargin": "EvA-MC",
                })
                frames.append(df)

                for m in MODELS:
                    path = (
                        NEW_EXT / m / d /
                        f"seed{s}" / f"{mode}.csv"
                    )
                    if not path.is_file():
                        raise FileNotFoundError(path)
                    frames.append(pd.read_csv(path))

    raw = pd.concat(frames, ignore_index=True)

    expected = {
        (d, m, mode, s, 0.1, ms)
        for d in DATASETS
        for m in (*MODELS, "TeCh", "EvA-MC")
        for mode in ("fixed", "important")
        for s in SEEDS
        for ms in (
            FIXED_SEEDS if mode == "fixed" else (0,)
        )
    }

    keys = list(zip(
        raw.dataset,
        raw.method,
        raw["mode"],
        raw.seed.astype(int),
        raw.ratio.astype(float).round(8),
        raw.mask_seed.astype(int),
    ))

    if (
        len(keys) != len(expected)
        or len(set(keys)) != len(keys)
        or set(keys) != expected
    ):
        raise RuntimeError(
            f"Incomplete TEST: {len(keys)}/{len(expected)}"
        )

    if not np.isfinite(
        raw[list(METRICS)].to_numpy(dtype=float)
    ).all():
        raise RuntimeError("Invalid metric values")

    SUMMARY.mkdir(parents=True, exist_ok=True)
    raw.to_csv(SUMMARY / "test_raw.csv", index=False)

    by_seed = raw.groupby(
        ["dataset", "method", "mode", "ratio", "seed"],
        as_index=False,
    )[list(METRICS)].mean()

    by_seed.to_csv(SUMMARY / "test_by_seed.csv", index=False)

    grouped = by_seed.groupby(
        ["dataset", "method", "mode", "ratio"]
    )[list(METRICS)].agg(["mean", "std"])

    grouped.columns = [
        f"{metric}_{stat}"
        for metric, stat in grouped.columns
    ]

    result = grouped.reset_index()
    result.to_csv(SUMMARY / "summary.csv", index=False)

    print("\n===== SEVEN-MODEL 10% SUMMARY =====", flush=True)
    print(
        result[
            ["dataset", "method", "mode",
             "MacroF1_mean", "MacroF1_std"]
        ].to_string(index=False),
        flush=True,
    )

    print(
        f"\nRESULT: {SUMMARY / 'summary.csv'}",
        flush=True,
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--phase",
        required=True,
        choices=("full", "external-one", "summary"),
    )
    parser.add_argument("--model", choices=MODELS)
    parser.add_argument("--dataset", choices=DATASETS)
    parser.add_argument("--seed", type=int, choices=SEEDS)
    parser.add_argument("--reference-csv", type=Path,
                   help="Optional APAVA random-test CSV for the historical comparison.")
    a = parser.parse_args()
    if a.reference_csv is not None and a.phase != "full":
        parser.error("--reference-csv requires --phase full")

    if a.phase == "external-one":
        if a.model is None or a.dataset is None or a.seed is None:
            parser.error("Model, dataset and seed are required")
        run_external_one(a.model, a.dataset, a.seed)
        return

    if a.phase == "summary":
        summarize()
        return

    checksums = preflight()

    run_paired(a.reference_csv)

    print("\n===== EXTERNAL MODELS 10% TEST =====", flush=True)

    for model in MODELS:
        for dataset in DATASETS:
            for seed in SEEDS:
                print(
                    f"\n[EXTERNAL] {model} {dataset} seed={seed}",
                    flush=True,
                )

                subprocess.run([
                    sys.executable, "-u", "-m",
                    "experiments.eval_fixed_important_10pct",
                    "--phase", "external-one",
                    "--model", model,
                    "--dataset", dataset,
                    "--seed", str(seed),
                ], check=True)

    summarize()

    changed = [
        name for name, digest in checksums.items()
        if hashlib.sha256(
            Path(name).read_bytes()
        ).hexdigest() != digest
    ]

    if changed:
        raise RuntimeError(
            "Original results changed unexpectedly: "
            + str(changed[:10])
        )

    print(
        "\nALL 10% TESTS FINISHED",
        flush=True,
    )
    print(
        "Original 30/50/70% CSVs unchanged",
        flush=True,
    )


if __name__ == "__main__":
    main()
