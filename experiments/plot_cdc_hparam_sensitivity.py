import csv
from pathlib import Path
from collections import defaultdict
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path("logs/CDC_HPARAM_SENSITIVITY")
INPUT = ROOT / "runs.csv"
OUTPUT = ROOT / "Figure_Hyperparameter_Sensitivity"

DATASETS = ["APAVA", "ADFTD", "PTB", "PTB-XL"]
PARAMS = ["lr", "margin-weight", "residual-limit"]
TITLES = [
    "(a) Learning rate",
    "(b) Margin weight",
    "(c) Residual limit",
]
COLORS = ["#277DA8", "#E09F3E", "#40916C", "#9D4EDD"]

if not INPUT.exists():
    raise SystemExit(f"Missing file: {INPUT}")

# 保留各配置最近一次成功结果
records = {}
with INPUT.open(newline="") as f:
    for r in csv.DictReader(f):
        if r["status"] != "OK" or not r["best_val_f1"]:
            continue
        key = (
            r["dataset"], r["parameter"],
            float(r["value"]), int(r["seed"])
        )
        records[key] = float(r["best_val_f1"])

grouped = defaultdict(list)
for (ds, param, value, seed), score in records.items():
    grouped[(ds, param, value)].append(score)

summary = []
for (ds, param, value), values in sorted(grouped.items()):
    a = np.array(values)
    summary.append({
        "dataset": ds,
        "parameter": param,
        "value": value,
        "mean": float(a.mean()),
        "std": float(a.std(ddof=1)) if len(a) > 1 else 0.,
        "n": len(a),
    })

if not summary:
    raise SystemExit(
        "No parsed validation F1 results. "
        "Check train.log and VAL-F1 regex."
    )

with (ROOT / "hparam_summary.csv").open(
    "w", newline=""
) as f:
    w = csv.DictWriter(f, fieldnames=summary[0].keys())
    w.writeheader()
    w.writerows(summary)

fig, axes = plt.subplots(1, 3, figsize=(13.5, 3.7))

for ax, param, title in zip(axes, PARAMS, TITLES):
    for dataset, color in zip(DATASETS, COLORS):
        rows = sorted(
            [
                r for r in summary
                if r["dataset"] == dataset
                and r["parameter"] == param
            ],
            key=lambda r: r["value"]
        )
        if not rows:
            continue

        x = np.arange(len(rows))
        y = np.array([r["mean"] for r in rows])
        s = np.array([r["std"] for r in rows])

        ax.plot(
            x, y, marker="o", linewidth=1.8,
            markersize=4, color=color, label=dataset
        )
        ax.fill_between(
            x, y-s, y+s, color=color, alpha=0.10
        )

    vals = sorted(set(
        r["value"] for r in summary
        if r["parameter"] == param
    ))
    ax.set_xticks(np.arange(len(vals)))
    ax.set_xticklabels([f"{v:g}" for v in vals], fontsize=8)
    ax.set_title(title, fontsize=11)
    ax.set_xlabel("Parameter value")
    ax.grid(alpha=0.18)
    ax.spines[["top", "right"]].set_visible(False)

axes[0].set_ylabel("Validation Macro-F1")
handles, labels = axes[0].get_legend_handles_labels()
fig.legend(
    handles, labels, loc="upper center",
    bbox_to_anchor=(0.5, 1.08),
    ncol=4, frameon=False
)
fig.tight_layout(rect=[0, 0, 1, 0.96])
fig.savefig(str(OUTPUT) + ".pdf", bbox_inches="tight")
fig.savefig(
    str(OUTPUT) + ".png",
    dpi=300, bbox_inches="tight"
)
plt.close(fig)

print("Saved:", str(OUTPUT) + ".pdf")
print("Saved:", str(OUTPUT) + ".png")
print("Saved:", ROOT / "hparam_summary.csv")

for ds in DATASETS:
    for param in PARAMS:
        rows = [
            r for r in summary
            if r["dataset"] == ds
            and r["parameter"] == param
        ]
        if rows:
            best = max(rows, key=lambda x: x["mean"])
            print(
                f"{ds:7s} {param:16s} "
                f"best={best['value']:g} "
                f"VAL-F1={best['mean']:.4f} "
                f"n={best['n']}"
            )

incomplete = [
    r for r in summary if r["n"] < 5
]
if incomplete:
    print(
        f"WARNING: {len(incomplete)} parameter settings "
        "have fewer than five seeds."
    )
