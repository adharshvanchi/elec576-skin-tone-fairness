"""Figure 1: example images per skin-type group + baseline per-group ROC-AUC with 95% CIs.

Reads results/metrics_summary.csv (from `python -m src.evaluate`) and writes
results/figures/fig1_baseline_gap.{png,pdf}.

Usage:
    python scripts/fig_baseline_gap.py
    python scripts/fig_baseline_gap.py --exps e1_dinov2_vits14   # only the chosen backbone
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))
from src.data.f17k import FST_GROUPS  # noqa: E402

# Categorical slots 1-3 of the reference palette (validated all-pairs, light mode).
SERIES = ["#257de0", "#f47230", "#00b894"]
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
NAMES = {"e0_resnet50": "ResNet-50", "e1_dinov2_vits14": "DINOv2 ViT-S/14", "e1b_dinov2_vitb14": "DINOv2 ViT-B/14"}
SPLIT_TITLES = {"test_external": "External test (Atlas Dermatologico)", "test_internal": "Internal test (DermaAmin)"}
# One malignant (basal cell carcinoma) training image per group, picked for clarity.
EXAMPLE_DIAGNOSIS = "basal cell carcinoma"


def pick_examples(seeds: tuple[int, int, int] = (2, 2, 3)) -> list[Path]:
    """One training image per FST group; `seeds` picks the random draw for each group (chosen by eye for clarity)."""
    df = pd.read_csv(REPO_ROOT / "splits" / "f17kc_train.csv")
    df = df[df["diagnosis"] == EXAMPLE_DIAGNOSIS]
    return [REPO_ROOT / "data" / "f17k" / df[df["fst_group"] == g].sample(1, random_state=s)["relpath"].iloc[0] for g, s in enumerate(seeds)]


def square(img: Image.Image) -> Image.Image:
    w, h = img.size
    s = min(w, h)
    return img.crop(((w - s) // 2, (h - s) // 2, (w + s) // 2, (h + s) // 2)).resize((400, 400))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--exps", nargs="+", default=list(NAMES))
    ap.add_argument("--splits", nargs="+", default=["test_external", "test_internal"])
    ap.add_argument("--example-seeds", type=int, nargs=3, default=[2, 2, 3])
    args = ap.parse_args()

    summ = pd.read_csv(REPO_ROOT / "results" / "metrics_summary.csv")
    exps = [e for e in args.exps if e in set(summ["exp"])]
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "text.color": TEXT, "axes.labelcolor": TEXT,
                         "xtick.color": TEXT2, "ytick.color": TEXT2, "axes.edgecolor": GRID})

    fig = plt.figure(figsize=(11, 7.2))
    gs = fig.add_gridspec(2, 6, height_ratios=[1, 1.45], hspace=0.38, wspace=0.5)

    # Row 1: example images
    for g, path in enumerate(pick_examples(tuple(args.example_seeds))):
        ax = fig.add_subplot(gs[0, 2 * g: 2 * g + 2])
        ax.imshow(square(Image.open(path).convert("RGB")))
        ax.set_axis_off()
        ax.set_title(f"Fitzpatrick {FST_GROUPS[g].replace('-', '–')}", fontsize=11, color=TEXT)
    fig.text(0.5, 0.955, f"Same diagnosis ({EXAMPLE_DIAGNOSIS}), different skin types", ha="center", fontsize=12, weight="bold")

    # Row 2: per-group AUC (malignant vs. benign), one panel per test split
    width = 0.8 / max(1, len(exps))
    for j, split in enumerate(args.splits):
        ax = fig.add_subplot(gs[1, 3 * j: 3 * j + 3])
        for i, exp in enumerate(exps):
            s = summ[(summ["exp"] == exp) & (summ["split"] == split)].set_index("metric")
            vals = [s.at[f"auc_mvb_g{g}", "mean"] for g in range(3)]
            lo = [s.at[f"auc_mvb_g{g}", "ci_lo"] for g in range(3)]
            hi = [s.at[f"auc_mvb_g{g}", "ci_hi"] for g in range(3)]
            x = np.arange(3) + (i - (len(exps) - 1) / 2) * width
            ax.bar(x, vals, width * 0.88, color=SERIES[i], label=NAMES.get(exp, exp), zorder=2)
            ax.errorbar(x, vals, yerr=[np.subtract(vals, lo), np.subtract(hi, vals)], fmt="none", ecolor=TEXT, elinewidth=1, capsize=2, zorder=3)
            for xi, v, h in zip(x, vals, hi):
                ax.text(xi, h + 0.012, f"{v:.2f}", ha="center", va="bottom", fontsize=7.5, color=TEXT)
            gap = s.at["gap_mvb", "mean"]
            ax.text(0.02, 0.97 - 0.065 * i, f"{NAMES.get(exp, exp)}: gap {gap:+.2f} "
                    f"[{s.at['gap_mvb', 'ci_lo']:+.2f}, {s.at['gap_mvb', 'ci_hi']:+.2f}]",
                    transform=ax.transAxes, fontsize=8, color=TEXT, va="top")
        ax.text(0.02, 0.97 - 0.065 * len(exps), "gap = AUC(I–II) − AUC(V–VI); > 0 means worse on darker skin",
                transform=ax.transAxes, fontsize=7.5, color=TEXT2, va="top")
        ax.set_xticks(range(3), [f"FST {g.replace('-', '–')}" for g in FST_GROUPS])
        ax.set_ylim(0.4, 1.25)
        ax.set_yticks(np.arange(0.4, 1.01, 0.1))
        ax.axhline(0.5, color=TEXT2, lw=0.8, ls="--", zorder=1)
        ax.grid(axis="y", color=GRID, lw=0.8, zorder=0)
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_title(SPLIT_TITLES.get(split, split), fontsize=11)
        if j == 0:
            ax.set_ylabel("ROC-AUC, malignant vs. benign")
    handles, labels = ax.get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=len(exps), frameon=False, bbox_to_anchor=(0.5, -0.005))
    fig.text(0.5, -0.04, "Bars: mean of 3 seeds; whiskers: 95% bootstrap CI. Dashed line: chance (0.5). "
             "Images: Fitzpatrick17k (DermaAmin), CC BY-NC-SA 3.0.", ha="center", fontsize=8, color=TEXT2)

    out = REPO_ROOT / "results" / "figures"
    out.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(out / f"fig1_baseline_gap.{ext}", dpi=200, bbox_inches="tight", facecolor="white")
    print(f"Wrote {out}/fig1_baseline_gap.{{png,pdf}}")


if __name__ == "__main__":
    main()
