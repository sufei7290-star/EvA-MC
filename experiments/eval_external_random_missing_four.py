"""Official random-missing TEST for five external models and seven-model figure."""

import argparse
import gc
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

MODELS = ["TimesNet", "ModernTCN", "Medformer", "MedGNN", "MambaSL"]
DATASETS = ["APAVA", "ADFTD", "PTB", "PTB-XL"]
SEEDS = [42, 43, 44, 45, 46]
RATIOS = [0.1, 0.3, 0.5, 0.7]
MASKS = [2026, 2027, 2028, 2029, 2030]

TRAIN = Path("logs/CDC_EXTERNAL_RETRAIN_V1")
OUT = Path("logs/EvA_MC_EXTERNAL_RANDOM_V1")
METRICS = ["MacroF1", "Accuracy", "AUROC"]


def checkpoint(m, d, s):
    return TRAIN / m / d / f"seed{s}" / "best.pth"


def result(m, d, s):
    return OUT / m / d / f"seed{s}" / "random.csv"


def verify(df, m, d, s):
    keys = set(zip(df.ratio.round(8), df.mask_seed.astype(int)))
    expected = {(r, ms) for r in RATIOS for ms in MASKS}

    if (
        len(df) != 20
        or keys != expected
        or set(df.dataset) != {d}
        or set(df.seed.astype(int)) != {s}
        or set(df.method) != {m}
        or set(df["mode"]) != {"random"}
        or not np.isfinite(
            df[["MacroF1", "Accuracy"]].to_numpy()
        ).all()
    ):
        raise RuntimeError(
            f"Incomplete/incompatible TEST CSV: {m} {d} seed{s}"
        )


def save(df, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    df.to_csv(tmp, index=False)
    tmp.replace(path)


def preflight():
    missing = []

    for m in MODELS:
        for d in DATASETS:
            for s in SEEDS:
                p = checkpoint(m, d, s)
                if not p.is_file():
                    missing.append(p)

    print(f"CHECKPOINT PREFLIGHT: {50-len(missing)}/50 found")

    for p in missing:
        print("MISSING", p)

    if missing:
        raise FileNotFoundError(
            "Missing external baseline checkpoints"
        )

    print("PREFLIGHT DONE; no training or TEST")


@torch.inference_mode()
def test(m, d, s):

    from evamc import protocol as official
    from experiments import external_baseline_scenarios as ext

    path = result(m, d, s)

    if path.exists():
        verify(pd.read_csv(path), m, d, s)
        print("SKIP verified", path, flush=True)
        return

    # Use the original official TEST loader and batching.
    backbone, loader, device = official.load_test(d, s)

    backbone.eval().requires_grad_(False)

    sample = next(iter(loader))[0].float().to(device)

    full = torch.ones(
        sample.shape[0],
        sample.shape[-1],
        dtype=torch.bool,
        device=device,
    )

    if d in ("ADFTD", "PTB-XL"):

        from evamc import masking as old

        _, base_logits = old.get_base(
            d, backbone, sample, full
        )

    else:

        from evamc import repair_apava_ptb as expand

        base_logits = expand.forward_logits(
            backbone, d, sample, full, sample, False
        )

    shape = (
        sample.shape[1],
        sample.shape[2],
        base_logits.shape[-1],
    )

    del backbone, sample, base_logits, full

    gc.collect()

    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # Load the existing trained checkpoint.
    ck = ext.checkpoint_info(
        checkpoint(m, d, s), m, d, s, shape
    )

    Model, src = ext.import_external(
        m,
        Path.home() / "sf/CDC_Baselines_Sources",
    )

    pinned = ck.get("source_commit", "unknown")
    current = ext.repo_commit(src)

    if (
        pinned != "unknown"
        and current != "unknown"
        and pinned != current
    ):
        raise RuntimeError(
            f"Model source changed: {pinned} != {current}"
        )

    model = Model(
        argparse.Namespace(**ck["config"])
    ).to(device)

    model.load_state_dict(
        ck["state_dict"], strict=True
    )

    model.eval().requires_grad_(False)

    protocol = dict(
        split="TEST",
        model=m,
        dataset=d,
        seed=s,
        ratios=RATIOS,
        mask_seeds=MASKS,
        missing="eval_final_test.apply_test_mask per sample",
        checkpoint=str(checkpoint(m, d, s)),
        source_commit=pinned,
        batch_size=loader.batch_size,
        config=ck["config"],
    )

    proto = path.with_name("random_protocol.json")

    encoded = json.dumps(
        protocol,
        indent=2,
        sort_keys=True,
        ensure_ascii=False,
    )

    if (
        proto.is_file()
        and proto.read_text(encoding="utf-8") != encoded
    ):
        raise RuntimeError(
            f"Frozen protocol mismatch: {proto}"
        )

    proto.parent.mkdir(
        parents=True, exist_ok=True
    )

    proto.write_text(
        encoded, encoding="utf-8"
    )

    rows = []

    for ratio in RATIOS:

        for ms in MASKS:

            gen = torch.Generator(
                device="cpu"
            ).manual_seed(ms)

            ys = []
            ps = []

            for batch in loader:

                x, y, pad = ext.batch_to_inputs(
                    batch, device, d, shape[2]
                )

                # EXACT official per-sample random missingness.
                xm, observed = official.apply_test_mask(
                    x, ratio, gen
                )

                assert observed.dtype == torch.bool
                assert observed.shape == (
                    x.shape[0], shape[1]
                )

                logits = ext.forward_logits(
                    model, xm, pad, shape[2]
                )

                ys.append(
                    y.cpu().numpy()
                )

                ps.append(
                    logits.softmax(-1).cpu().numpy()
                )

            row = dict(
                dataset=d,
                seed=s,
                ratio=ratio,
                mask_seed=ms,
                method=m,
                mode="random",
            )

            row.update(
                official.calculate_metrics(
                    np.concatenate(ys),
                    np.concatenate(ps),
                )
            )

            rows.append(row)

            print(
                f"{m} {d} seed={s} "
                f"ratio={ratio:.0%} "
                f"mask={ms} "
                f"F1={row['MacroF1']:.3f}",
                flush=True,
            )

    frame = pd.DataFrame(rows)

    verify(frame, m, d, s)

    save(frame, path)

    print("SAVED", path, flush=True)


def external_rows():

    rows = []

    for m in MODELS:
        for d in DATASETS:
            for s in SEEDS:

                p = result(m, d, s)

                if not p.is_file():
                    raise FileNotFoundError(
                        f"Incomplete external random TEST: {p}"
                    )

                df = pd.read_csv(p)

                verify(df, m, d, s)

                rows.append(df)

    return pd.concat(
        rows, ignore_index=True
    )


def aggregate(df, prefix):

    folder = OUT / "summary"

    save(
        df,
        folder / f"{prefix}_raw.csv",
    )

    byseed = df.groupby(
        ["dataset", "ratio", "method", "seed"],
        as_index=False,
    )[METRICS].mean()

    save(
        byseed,
        folder / f"{prefix}_by_seed.csv",
    )

    summary = byseed.groupby(
        ["dataset", "ratio", "method"]
    )[METRICS].agg(["mean", "std"])

    summary.columns = [
        f"{k}_{stat}"
        for k, stat in summary.columns
    ]

    summary = summary.reset_index()

    summary["n_seeds"] = 5

    save(
        summary,
        folder / f"{prefix}_summary.csv",
    )

    return summary


def paired_rows():

    parts = []

    for d in DATASETS:
        for s in SEEDS:

            sources = [
                (
                    "CDC_FOUR_10_30_TEST",
                    [0.1, 0.3],
                ),
                (
                    "CDC_FOUR_EVIDENCEMARGIN_TEST",
                    [0.5, 0.7],
                ),
            ]

            for directory, rates in sources:

                path = (
                    Path("logs")
                    / directory
                    / d
                    / f"seed{s}.csv"
                )

                if not path.exists():
                    raise FileNotFoundError(
                        f"Missing paired official TEST: {path}"
                    )

                df = pd.read_csv(path)

                df = df[
                    df.method.isin([
                        "Base",
                        "EvidenceMargin",
                    ])
                ].copy()

                keys = set(
                    zip(
                        df.ratio.round(8),
                        df.mask_seed.astype(int),
                        df.method,
                    )
                )

                expected = {
                    (r, ms, name)
                    for r in rates
                    for ms in MASKS
                    for name in [
                        "Base",
                        "EvidenceMargin",
                    ]
                }

                if (
                    len(df) != 20
                    or keys != expected
                    or set(df.dataset) != {d}
                    or set(df.seed.astype(int)) != {s}
                ):
                    raise RuntimeError(
                        f"Official paired protocol mismatch: {path}"
                    )

                df["method"] = df.method.replace({
                    "Base": "TeCh (paired Base)",
                    "EvidenceMargin": "EvA-MC",
                })

                df["mode"] = "random"

                parts.append(df)

    return pd.concat(
        parts, ignore_index=True
    )


def plot():

    import matplotlib
    matplotlib.use("Agg")

    import matplotlib.pyplot as plt

    combined = pd.concat(
        [
            external_rows(),
            paired_rows(),
        ],
        ignore_index=True,
    )

    keys = [
        "dataset",
        "seed",
        "ratio",
        "mask_seed",
        "method",
    ]

    if (
        len(combined) != 1400
        or combined.duplicated(keys).any()
    ):
        raise RuntimeError(
            "Seven-model TEST missing/duplicated points"
        )

    table = aggregate(
        combined,
        "seven_method_random",
    )

    order = MODELS + [
        "TeCh (paired Base)",
        "EvA-MC",
    ]

    colors = [
        "#4379A9",
        "#E4A041",
        "#52A087",
        "#9471AE",
        "#A37C92",
        "#626262",
        "#C83636",
    ]

    fig, axes = plt.subplots(
        1, 2, figsize=(12, 4.7)
    )

    for ax, d in zip(axes, DATASETS):

        for name, color in zip(order, colors):

            part = table[
                (table.dataset == d)
                & (table.method == name)
            ].sort_values("ratio")

            ax.errorbar(
                part.ratio * 100,
                part.MacroF1_mean,
                yerr=part.MacroF1_std,
                marker="o",
                linewidth=1.8,
                capsize=2,
                label=name,
                color=color,
            )

        ax.set_title(d)

        ax.set_xticks(
            [10, 30, 50, 70]
        )

        ax.set_xlabel(
            "Nominal missing channels (%)"
        )

        ax.set_ylabel(
            "Macro-F1 (%)"
        )

        ax.grid(alpha=0.2)

    handles, labels = (
        axes[0].get_legend_handles_labels()
    )

    fig.legend(
        handles,
        labels,
        loc="lower center",
        ncol=4,
        frameon=False,
    )

    fig.subplots_adjust(
        bottom=0.23,
        wspace=0.23,
    )

    folder = OUT / "summary"

    for ext in ["png", "pdf"]:

        f = (
            folder
            / f"EvA_MC_seven_methods_random.{ext}"
        )

        fig.savefig(
            f,
            dpi=300,
            bbox_inches="tight",
        )

        print(
            "FIGURE SAVED", f
        )

    plt.close(fig)

    print(
        "WARNING: Verify historical APAVA "
        "TeChOriginal vs paired Base discrepancy "
        "before paper publication."
    )


def main():

    p = argparse.ArgumentParser()

    p.add_argument(
        "--phase",
        required=True,
        choices=[
            "preflight",
            "test",
            "summary",
            "plot",
        ],
    )

    p.add_argument(
        "--model",
        choices=MODELS,
    )

    p.add_argument(
        "--dataset",
        choices=DATASETS,
    )

    p.add_argument(
        "--seed",
        type=int,
        choices=SEEDS,
    )

    a = p.parse_args()

    if a.phase == "preflight":

        preflight()

    elif a.phase == "test":

        if (
            a.model is None
            or a.dataset is None
            or a.seed is None
        ):
            p.error(
                "test requires --model, --dataset and --seed"
            )

        test(
            a.model,
            a.dataset,
            a.seed,
        )

    elif a.phase == "summary":

        print(
            aggregate(
                external_rows(),
                "external_random",
            ).to_string(index=False)
        )

    else:

        plot()


if __name__ == "__main__":
    main()
