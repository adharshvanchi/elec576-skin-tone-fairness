"""Figure 2: pipeline diagram (data -> splits + external test -> model + fix -> fairness evaluation).

Writes results/figures/fig2_pipeline.{png,pdf}. F17k-C counts are read from the split CSVs;
DDI counts are the published ones (Daneshjou et al. 2022), so the script runs without DDI on disk.
With --poster, also writes fig2_pipeline_poster.{png,pdf}: same layout, shorter text,
larger type for the 48 in poster.

Usage:
    python scripts/fig_pipeline.py [--poster]
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

REPO_ROOT = Path(__file__).resolve().parents[1]
ACCENT, ACCENT_BG = "#257de0", "#eaf2fc"
TEXT, TEXT2, LINE, PANEL = "#191919", "#666666", "#c9c9c9", "#f6f6f6"
DDI_N, DDI_DARK = 656, 207  # published DDI counts (Daneshjou et al. 2022)


# Font sizes and title->body offset (data units) for the report and poster versions.
STYLE = {False: dict(head=12.5, title=11.5, body=9.6, small=8.5, body_dy=0.68, title_dy=0.22, ls=1.45, size=(15, 5.2)),
         True: dict(head=13, title=11.5, body=10.5, small=10, body_dy=0.5, title_dy=0.2, ls=1.4, size=(10.4, 4.15))}


def box(ax, x, y, w, h, title, body, st, accent=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.12",
                                fc=ACCENT_BG if accent else PANEL, ec=ACCENT if accent else LINE, lw=1.4))
    ax.text(x + 0.18, y + h - st["title_dy"], title, ha="left", va="top", fontsize=st["title"], weight="bold", color=TEXT)
    ax.text(x + 0.18, y + h - st["body_dy"], body, ha="left", va="top", fontsize=st["body"], color=TEXT, linespacing=st["ls"])


def arrow(ax, x0, y0, x1, y1):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=16, lw=1.6, color=TEXT2))


def texts(sp: dict, poster: bool) -> dict:
    n_all = sum(len(d) for d in sp.values())
    n_dx = pd.concat(sp.values())["diagnosis"].nunique()
    tr, va, ti = (f"{len(sp[k]):,}" for k in ("train", "val", "test_internal"))
    if poster:
        return dict(
            heads=("1  Data", "2  Splits", "3  Model + fix", "4  Evaluation"),
            data=("Fitzpatrick17k-C", f"{n_all:,} photos\n{n_dx} conditions\n(one source site)\n\n3 labels:\nnon-neoplastic,\nbenign, malignant\n\n"
                  "Skin type I–VI, as\nI–II / III–IV / V–VI"),
            derm=("F17k-C splits", f"train {tr} · val {va}\ninternal test {ti}"),
            ddi=("DDI: external test", f"{DDI_N} biopsied photos\n{DDI_DARK} on FST V–VI\nscored only"),
            model=("DINOv2 ViT-S/14", "fine-tuned, 3 seeds\nscore = P(malignant)"),
            fixes=("One fix per run", "E2  color shift\nE3  balanced sampling\nE4  Group DRO"),
            evals=("AUC per skin type", "malignant vs. benign\n\nGap = AUC(I–II)\n         − AUC(V–VI)\n\n"
                   "Win: |gap| shrinks and\nAUC drops ≤ 2 pts\n\n95% bootstrap CIs"),
            route="test images: scored only, never used for training or tuning")
    return dict(
        heads=("1  Data", "2  Splits and test sets", "3  Model + one fix", "4  Fairness evaluation"),
        data=("Fitzpatrick17k-C", f"Cleaned clinical photos from\none of its two source websites\n{n_all:,} images, {n_dx} conditions\n\nLabel: non-neoplastic /\nbenign / malignant\n\n"
              "Skin type: Fitzpatrick I–VI,\ngrouped I–II, III–IV, V–VI"),
        derm=("F17k-C splits", f"→ train / tune\ntrain {tr} · val {va}\ninternal test {ti}"),
        ddi=("DDI (Stanford)", f"External test: {DDI_N} biopsy-\nconfirmed photos, balanced by\nskin type ({DDI_DARK} FST V–VI)"),
        model=("DINOv2 ViT-S/14", "Pretrained vision transformer,\nfully fine-tuned, 3 seeds\nScore = P(malignant)"),
        fixes=("Fixes (one per run)", "E2  skin-tone color shift\nE3  balanced sampling\nE4  Group DRO"),
        evals=("Per skin-type ROC-AUC", "Malignant vs. benign tumors,\nper group I–II / III–IV / V–VI\n\nGap = AUC(I–II) − AUC(V–VI)\n\n"
               "Fix wins if |gap| shrinks and\noverall AUC drops ≤ 2 points\n\n95% bootstrap CIs; disease-\nmix-adjusted gap"),
        route="test images: scored only, never used for training, tuning or checkpoint choice")


def draw(sp: dict, poster: bool) -> None:
    st, t = STYLE[poster], texts(sp, poster)
    plt.rcParams.update({"font.family": "DejaVu Sans"})
    fig, ax = plt.subplots(figsize=st["size"])
    ax.set_xlim(0, 15), ax.set_ylim(-0.25, 5.2), ax.axis("off")

    for x, h in zip((0.2, 3.75, 7.55, 11.35), t["heads"]):
        ax.text(x, 5.05, h, fontsize=st["head"], weight="bold", color=ACCENT, va="top")
    box(ax, 0.2, 0.55, 3.1, 4.0, *t["data"], st)
    box(ax, 3.75, 2.75, 3.35, 1.8, *t["derm"], st)
    box(ax, 3.75, 0.55, 3.35, 1.85, *t["ddi"], st, accent=True)
    box(ax, 7.55, 2.75, 3.35, 1.8, *t["model"], st)
    box(ax, 7.55, 0.55, 3.35, 1.85, *t["fixes"], st, accent=True)
    box(ax, 11.35, 0.55, 3.45, 4.0, *t["evals"], st)

    arrow(ax, 3.3, 3.65, 3.75, 3.65)
    arrow(ax, 7.1, 3.65, 7.55, 3.65)
    if not poster:  # no room between the boxes at poster type size
        ax.text(7.33, 3.85, "fit", ha="center", fontsize=st["small"], color=TEXT2)
    arrow(ax, 9.22, 2.4, 9.22, 2.75)
    arrow(ax, 10.9, 3.65, 11.35, 3.65)
    if not poster:
        ax.text(11.12, 3.85, "score", ha="center", fontsize=st["small"], color=TEXT2)
    # Test images route under the model column straight to evaluation.
    ax.plot([5.42, 5.42, 13.07], [0.55, 0.25, 0.25], color=TEXT2, lw=1.6, solid_capstyle="round")
    arrow(ax, 13.07, 0.25, 13.07, 0.55)
    ax.text(9.22, 0.17, t["route"], fontsize=st["small"], color=TEXT2, ha="center", va="top")

    out = REPO_ROOT / "results" / "figures"
    name = "fig2_pipeline_poster" if poster else "fig2_pipeline"
    for ext_ in ("png", "pdf"):
        fig.savefig(out / f"{name}.{ext_}", dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Wrote {out}/{name}.{{png,pdf}}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--poster", action="store_true", help="also write the poster version")
    args = ap.parse_args()
    sp = {s: pd.read_csv(REPO_ROOT / "splits" / f"f17kc_{s}.csv") for s in ["train", "val", "test_internal"]}
    for poster in ([False, True] if args.poster else [False]):
        draw(sp, poster)


if __name__ == "__main__":
    main()
