import argparse
import subprocess
import sys
import time
from pathlib import Path

import pandas as pd

ROOT = Path("logs/CDC_HPARAM_MAIN_ALIGNED_5E")

DATASETS = ["APAVA", "ADFTD", "PTB", "PTB-XL"]
SEEDS = [42, 43, 44, 45, 46]

BASE = {
    "lr": 1e-3,
    "margin-weight": 0.1,
    "residual-limit": 0.5,
}

GRID = {
    "lr": [3e-4, 5e-4, 1e-3, 2e-3, 3e-3],
    "margin-weight": [0.02, 0.05, 0.1, 0.2, 0.4],
    "residual-limit": [0.1, 0.2, 0.3, 0.5, 0.7],
}

EPOCHS = 5
VARIANT = "EvidenceMargin"


def tag(param, value):
    if param == "base":
        return "base"
    return f"{param}_{value:g}"


def history_path(dataset, seed, name):
    return (
        ROOT / "checkpoints" / name
        / dataset / f"seed{seed}"
        / f"{VARIANT}_history.csv"
    )


def best_score(path):
    if not path.exists():
        return None
    try:
        df = pd.read_csv(path)
        scores = pd.to_numeric(
            df["VAL_F1"], errors="coerce"
        ).dropna()
        if len(df) != EPOCHS or scores.empty:
            return None
        return float(scores.max())
    except (OSError, KeyError, ValueError):
        return None


def build_jobs():
    jobs = []
    for dataset in DATASETS:
        for seed in SEEDS:
            jobs.append((dataset, seed, "base", None))
            for param, values in GRID.items():
                for value in values:
                    if value == BASE[param]:
                        continue
                    jobs.append((dataset, seed, param, value))
    return jobs


def save_results():
    rows = []
    for dataset in DATASETS:
        for seed in SEEDS:
            for param, values in GRID.items():
                for value in values:
                    name = (
                        "base" if value == BASE[param]
                        else tag(param, value)
                    )
                    score = best_score(
                        history_path(dataset, seed, name)
                    )
                    if score is None:
                        continue
                    rows.append({
                        "dataset": dataset,
                        "seed": seed,
                        "parameter": param,
                        "value": value,
                        "best_val_f1": score,
                        "reference": value == BASE[param],
                        "epochs": EPOCHS,
                    })

    if not rows:
        return

    raw = pd.DataFrame(rows)
    raw.to_csv(ROOT / "runs.csv", index=False)

    summary = (
        raw.groupby(
            ["dataset", "parameter", "value"],
            as_index=False
        )
        .agg(
            mean_f1=("best_val_f1", "mean"),
            std_f1=("best_val_f1", "std"),
            n=("best_val_f1", "count"),
        )
    )
    summary.to_csv(
        ROOT / "summary.csv", index=False
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--smoke", action="store_true"
    )
    args = parser.parse_args()

    ROOT.mkdir(parents=True, exist_ok=True)
    jobs = build_jobs()

    if args.smoke:
        jobs = [jobs[0]]

    total = len(jobs)

    for index, (dataset, seed, param, value) in enumerate(
        jobs, 1
    ):
        name = tag(param, value)
        outdir = ROOT / "checkpoints" / name
        hist = history_path(dataset, seed, name)

        if best_score(hist) is not None:
            print(
                f"[{index}/{total}] SKIP "
                f"{dataset} seed={seed} {name}",
                flush=True,
            )
            save_results()
            continue

        config = BASE.copy()
        if param != "base":
            config[param] = value

        module = (
            "evamc.train_apava_ptb"
            if dataset in ("APAVA", "PTB")
            else "evamc.train_adftd_ptbxl"
        )

        command = [
            sys.executable, "-u", "-m", module,
            "--dataset", dataset,
            "--seed", str(seed),
            "--variant", VARIANT,
            "--epochs", str(EPOCHS),
            "--lr", str(config["lr"]),
            "--margin-weight",
            str(config["margin-weight"]),
            "--residual-limit",
            str(config["residual-limit"]),
            "--outdir", str(outdir),
        ]

        print(
            f"\n========== [{index}/{total}] ==========\n"
            f"Dataset={dataset}, seed={seed}, "
            f"parameter={name}\n"
            f"lr={config['lr']}, "
            f"margin={config['margin-weight']}, "
            f"residual={config['residual-limit']}\n"
            f"COMMAND: {' '.join(command)}",
            flush=True,
        )

        start = time.time()
        subprocess.run(command, check=True)

        score = best_score(hist)
        if score is None:
            raise RuntimeError(
                f"Missing or invalid history: {hist}"
            )

        save_results()

        print(
            f"[DONE] best_VAL_F1={score:.4f} "
            f"elapsed_min={(time.time()-start)/60:.2f}",
            flush=True,
        )

    save_results()
    print("\nALL REQUESTED JOBS FINISHED", flush=True)
    print("Results:", ROOT / "summary.csv", flush=True)


if __name__ == "__main__":
    main()
