"""Figure 2: pipeline diagram (data -> split by website -> model + fix -> fairness evaluation).

Writes results/figures/fig2_pipeline.{png,pdf}. Counts are read from the split CSVs.

Usage:
    python scripts/fig_pipeline.py
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

REPO_ROOT = Path(__file__).resolve().parents[1]
ACCENT, ACCENT_BG = "#257de0", "#eaf2fc"
TEXT, TEXT2, LINE, PANEL = "#191919", "#666666", "#c9c9c9", "#f6f6f6"


def box(ax, x, y, w, h, title, body, accent=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.12",
                                fc=ACCENT_BG if accent else PANEL, ec=ACCENT if accent else LINE, lw=1.4))
    ax.text(x + 0.18, y + h - 0.22, title, ha="left", va="top", fontsize=11.5, weight="bold", color=TEXT)
    ax.text(x + 0.18, y + h - 0.68, body, ha="left", va="top", fontsize=9.6, color=TEXT, linespacing=1.45)


def arrow(ax, x0, y0, x1, y1):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=16, lw=1.6, color=TEXT2))


def main() -> None:
    sp = {s: pd.read_csv(REPO_ROOT / "splits" / f"f17kc_{s}.csv") for s in ["train", "val", "test_internal", "test_external"]}
    n_all = sum(len(d) for d in sp.values())
    n_dx = pd.concat(sp.values())["diagnosis"].nunique()
    ext = sp["test_external"]
    dark_tumors = int(((ext["fst_group"] == 2) & ext["label"].isin([1, 2])).sum())

    plt.rcParams.update({"font.family": "DejaVu Sans"})
    fig, ax = plt.subplots(figsize=(15, 5.2))
    ax.set_xlim(0, 15), ax.set_ylim(-0.25, 5.2), ax.axis("off")

    # Column headers
    for x, t in ((0.2, "1  Data"), (3.75, "2  Split by website"), (7.55, "3  Model + one fix"), (11.35, "4  Fairness evaluation")):
        ax.text(x, 5.05, t, fontsize=12.5, weight="bold", color=ACCENT, va="top")

    box(ax, 0.2, 0.55, 3.1, 4.0, "Fitzpatrick17k-C",
        f"Cleaned clinical photos\n{n_all:,} images, {n_dx} conditions\n\nLabel: non-neoplastic /\nbenign / malignant\n\n"
        "Skin type: Fitzpatrick I–VI,\ngrouped I–II, III–IV, V–VI")

    box(ax, 3.75, 2.75, 3.35, 1.8, "DermaAmin website",
        f"→ train / tune\ntrain {len(sp['train']):,} · val {len(sp['val']):,}\ninternal test {len(sp['test_internal']):,}")
    box(ax, 3.75, 0.55, 3.35, 1.85, "Atlas Dermatologico",
        f"website → external test,\n{len(ext):,} images (≈ a new clinic)\n{dark_tumors} tumors on FST V–VI", accent=True)

    box(ax, 7.55, 2.75, 3.35, 1.8, "DINOv2 ViT-S/14",
        "Pretrained vision transformer,\nfully fine-tuned, 3 seeds\nScore = P(malignant)")
    box(ax, 7.55, 0.55, 3.35, 1.85, "Fixes (one per run)",
        "E2  skin-tone color shift\nE3  balanced sampling\nE4  Group DRO", accent=True)

    box(ax, 11.35, 0.55, 3.45, 4.0, "Per skin-type ROC-AUC",
        "Malignant vs. benign tumors,\nper group I–II / III–IV / V–VI\n\nGap = AUC(I–II) − AUC(V–VI)\n\n"
        "Fix wins if |gap| shrinks and\noverall AUC drops ≤ 2 points\n\n95% bootstrap CIs; disease-\nmix-adjusted gap")

    arrow(ax, 3.3, 3.65, 3.75, 3.65)
    arrow(ax, 3.3, 1.45, 3.75, 1.45)
    arrow(ax, 7.1, 3.65, 7.55, 3.65)
    ax.text(7.33, 3.85, "fit", ha="center", fontsize=8.5, color=TEXT2)
    arrow(ax, 9.22, 2.4, 9.22, 2.75)
    arrow(ax, 10.9, 3.65, 11.35, 3.65)
    ax.text(11.12, 3.85, "score", ha="center", fontsize=8.5, color=TEXT2)
    # Test images route under the model column straight to evaluation.
    ax.plot([5.42, 5.42, 13.07], [0.55, 0.25, 0.25], color=TEXT2, lw=1.6, solid_capstyle="round")
    arrow(ax, 13.07, 0.25, 13.07, 0.55)
    ax.text(9.22, 0.17, "test images: scored only, never used for training, tuning or checkpoint choice",
            fontsize=8.5, color=TEXT2, ha="center", va="top")

    out = REPO_ROOT / "results" / "figures"
    for ext_ in ("png", "pdf"):
        fig.savefig(out / f"fig2_pipeline.{ext_}", dpi=200, bbox_inches="tight", facecolor="white")
    print(f"Wrote {out}/fig2_pipeline.{{png,pdf}}")


if __name__ == "__main__":
    main()
