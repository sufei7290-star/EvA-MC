from pathlib import Path
import csv
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator

ROOT = Path("logs/FIG2_MOTIVATION_FINAL_V1")
OUT = ROOT / "paper"

COLUMN_MAP = {
    "rho": "rho_recon_vs_margin_mean",
    "osp": "mean_shift_osp_relL2_mean",
    "naive": "mean_shift_naive_relL2_mean",
    "positive": "q_temporal_positive_fraction_mean",
    "negative": "q_temporal_negative_fraction_mean",
    "margin": "mean_q_minus_alpha1_margin_mean",
}

SUMMARY = ROOT / "figure2_summary.csv"


def load_summary(path):
    """Use only the summary written by analysis/fig2_motivation_v1.py."""
    if not path.is_file():
        raise FileNotFoundError(
            f"Missing Figure 2 summary: {path}. "
            "If all five raw seed files are available, run "
            "python run.py study fig2-analysis --execute --mode summary "
            "from the project root."
        )

    with path.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        required = {"ratio", *COLUMN_MAP.values()}
        missing = required.difference(reader.fieldnames or ())
        if missing:
            raise ValueError(f"{path}: missing columns: {sorted(missing)}")
        rows = list(reader)

    if len(rows) != 4:
        raise ValueError(f"{path}: expected one row for each of four missing ratios.")
    try:
        rows.sort(key=lambda row: float(row["ratio"]))
        ratios = np.array([float(row["ratio"]) for row in rows])
        data = {
            key: np.array([float(row[column]) for row in rows])
            for key, column in COLUMN_MAP.items()
        }
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{path}: invalid numeric value in the summary.") from exc

    if np.max(ratios) <= 1:
        ratios *= 100
    if not np.allclose(ratios, [10, 30, 50, 70]):
        raise ValueError(f"{path}: expected missing ratios of 10%, 30%, 50% and 70%.")
    data["ratio"] = ratios
    print("[SOURCE] CSV:", path)
    return data


d = load_summary(SUMMARY)
x = d["ratio"]

# 数据有效性检查
for key, value in d.items():
    if not np.all(np.isfinite(value)):
        raise ValueError(
            f"Non-finite values in {key}"
        )

if not np.allclose(
    d["positive"] + d["negative"],
    np.ones(4), atol=0.002
):
    raise ValueError(
        "Positive and negative fractions "
        "do not sum to one."
    )

# 论文风格
BLUE = "#527F91"
RUST = "#B77C68"
DARK = "#293643"
GRAY = "#78858E"
GRID = "#E4E9EC"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.titlesize": 11.5,
    "axes.labelsize": 10,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "legend.fontsize": 9,
    "axes.linewidth": 0.9,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "savefig.facecolor": "white",
    "figure.facecolor": "white",
})

fig, axes = plt.subplots(
    1, 3, figsize=(14.4, 4.15),
    gridspec_kw={"wspace": 0.32}
)

# ========= (a) =========
ax = axes[0]

ax.axhline(
    0, color=GRAY, linewidth=1,
    linestyle="--", alpha=0.8
)

ax.plot(
    x, d["rho"],
    color=BLUE, linewidth=2.1,
    marker="o", markersize=6.5,
    markeredgecolor="white",
    markeredgewidth=1.0,
    zorder=3
)

for xx, yy in zip(x, d["rho"]):
    ax.annotate(
        f"{yy:.3f}",
        (xx, yy),
        xytext=(0, 9),
        textcoords="offset points",
        ha="center",
        fontsize=8.5,
        color=DARK
    )

ax.set_title(
    "(a) Reconstruction–decision mismatch",
    pad=15, weight="semibold"
)
ax.set_xlabel("Missing-channel ratio (%)")
ax.set_ylabel(
    "Spearman correlation\n"
    "(reconstruction MSE vs. margin gain)"
)

ax.set_xlim(3, 77)
ax.set_ylim(-0.05, 0.19)
ax.set_xticks(x)
ax.yaxis.set_major_locator(MultipleLocator(0.05))
ax.grid(axis="y", color=GRID, linewidth=0.8)

# ========= (b) =========
ax = axes[1]

ax.plot(
    x, d["naive"],
    color=RUST, linewidth=2.2,
    marker="s", markersize=6,
    label="Naive mean pooling"
)
ax.plot(
    x, d["osp"],
    color=BLUE, linewidth=2.2,
    marker="o", markersize=6,
    label="Observed-set pooling"
)

ax.fill_between(
    x, d["osp"], d["naive"],
    color=BLUE, alpha=0.09
)

ax.set_title(
    "(b) Missing-aware aggregation",
    pad=15, weight="semibold"
)
ax.set_xlabel("Missing-channel ratio (%)")
ax.set_ylabel(
    "Relative L2 representation shift\n"
    "(from full observation)"
)

ax.set_xlim(3, 77)
ax.set_ylim(0.1, 0.91)
ax.set_xticks(x)
ax.grid(axis="y", color=GRID, linewidth=0.8)

ax.legend(
    loc="upper left",
    frameon=False,
    handlelength=2.0
)

# ========= (c) =========
ax = axes[2]

width = 13

pos = d["positive"] * 100
neg = d["negative"] * 100

ax.bar(
    x, pos, width=width,
    color=BLUE, edgecolor="white",
    linewidth=0.8,
    label="Positive effect"
)
ax.bar(
    x, neg, bottom=pos,
    width=width, color=RUST,
    edgecolor="white",
    linewidth=0.8,
    label="Negative effect"
)

for xx, pp, nn in zip(x, pos, neg):
    ax.text(
        xx, pp / 2, f"{pp:.1f}%",
        ha="center", va="center",
        fontsize=9, color="white",
        weight="semibold"
    )
    ax.text(
        xx, pp + nn / 2, f"{nn:.1f}%",
        ha="center", va="center",
        fontsize=9, color="white",
        weight="semibold"
    )

ax.set_title(
    "(c) Sample-dependent temporal effects",
    pad=15, weight="semibold"
)
ax.set_xlabel("Missing-channel ratio (%)")
ax.set_ylabel("Proportion of samples (%)")
ax.set_xticks(x)
ax.set_ylim(0, 108)
ax.set_yticks([0, 20, 40, 60, 80, 100])
ax.set_xlim(0, 80)

# 图例放在图外，不遮挡柱子
ax.legend(
    loc="upper center",
    bbox_to_anchor=(0.5, -0.21),
    ncol=2, frameon=False,
    columnspacing=1.0
)

# ========= Shared formatting =========
for ax in axes:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(GRAY)
    ax.spines["bottom"].set_color(GRAY)
    ax.tick_params(
        axis="both",
        direction="out",
        length=4, width=0.8,
        colors=DARK
    )
    ax.title.set_color(DARK)
    ax.xaxis.label.set_color(DARK)
    ax.yaxis.label.set_color(DARK)

fig.subplots_adjust(
    left=0.065, right=0.985,
    top=0.88, bottom=0.27,
    wspace=0.36
)

OUT.mkdir(parents=True, exist_ok=True)
base = OUT / "Figure2_Motivation_Paper"

fig.savefig(
    str(base) + ".pdf",
    bbox_inches="tight", pad_inches=0.12
)
fig.savefig(
    str(base) + ".svg",
    bbox_inches="tight", pad_inches=0.12
)
fig.savefig(
    str(base) + ".png",
    dpi=400,
    bbox_inches="tight", pad_inches=0.12
)
plt.close(fig)

print("\n========== FIGURE 2 READY ==========")
for ext in [".pdf", ".svg", ".png"]:
    print(str(base) + ext)

print("\n========== VERIFIED SUMMARY ==========")
for i in range(4):
    print(
        f"Ratio={x[i]:.0f}% "
        f"rho={d['rho'][i]:.4f} "
        f"OSP={d['osp'][i]:.4f} "
        f"Naive={d['naive'][i]:.4f} "
        f"Positive={pos[i]:.2f}%"
    )
