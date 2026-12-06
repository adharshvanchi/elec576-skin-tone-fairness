"""B5 / Figure 4: Grad-CAM heatmaps on light vs. dark skin, correct and incorrect.

Model: E1 baseline (DINOv2 ViT-S/14), seed 0. Images: internal F17k-C test
malignant tumors, FST I-II vs. V-VI (Dec 6: F17k images are CC BY-NC-SA; DDI
images cannot be redistributed). Chosen by rule, not by hand (decided Dec 2):
    correct   = argmax prediction is "malignant"; the 2 with the highest P(malignant)
    incorrect = argmax prediction is not "malignant"; the 2 with the lowest P(malignant)

Grad-CAM (Selvaraju et al. 2017) for the malignant logit, on the normalized
input of the last transformer block (its norm1 output): the 16x16 patch tokens act as the feature map, channel
weights are the mean gradient over patches, and the map is ReLU(sum of
weighted channels), upsampled to the 224 px input.

Writes results/figures/fig4_gradcam.{png,pdf} and results/fig4_gradcam_cases.csv.
With --poster, also writes fig4_gradcam_poster.{png,pdf}: same images and maps,
larger text, abbreviated diagnoses, no in-figure title or footnote.

With --report, also writes fig4_gradcam_report.{png,pdf}: one row per skin group,
each photo beside its map (short and wide, for the two-column report).

Usage:
    python scripts/fig_gradcam.py [--poster] [--report]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src.data.datasets import default_transforms  # noqa: E402
from src.data.f17k import MALIGNANT  # noqa: E402
from src.train import build_model  # noqa: E402

PROB_COLS = ["p_non_neoplastic", "p_benign", "p_malignant"]
TEXT, TEXT2 = "#191919", "#666666"
# Poster abbreviations (explained in the poster caption).
ABBREV = {"squamous cell carcinoma": "SCC", "basal cell carcinoma": "BCC", "kaposi sarcoma": "Kaposi sarcoma",
          "malignant melanoma": "melanoma", "superficial spreading melanoma ssm": "melanoma (SSM)", "actinic keratosis": "AK", "mycosis fungoides": "MF"}


class GradCAM:
    """Grad-CAM on a timm ViT's last block; returns a (H, W) map in [0, 1]."""

    def __init__(self, model: torch.nn.Module):
        self.model = model
        self.n_prefix = model.num_prefix_tokens
        self.grid = model.patch_embed.grid_size
        self.acts = self.grads = None
        # Hook the last block's first LayerNorm: the head reads only the CLS token, so the last
        # block's patch *outputs* get zero gradient; its normalized *inputs* feed the CLS token
        # through that block's attention (the usual ViT Grad-CAM target).
        model.blocks[-1].norm1.register_forward_hook(self._fwd)

    def _fwd(self, _m, _i, out):
        self.acts = out
        out.register_hook(lambda g: setattr(self, "grads", g))

    def __call__(self, x: torch.Tensor, cls: int) -> tuple[np.ndarray, float]:
        self.model.zero_grad(set_to_none=True)
        logits = self.model(x)
        logits[0, cls].backward()
        a = self.acts[0, self.n_prefix:]  # (patches, channels)
        g = self.grads[0, self.n_prefix:]
        cam = F.relu((a * g.mean(0)).sum(1)).reshape(1, 1, *self.grid)
        cam = F.interpolate(cam, size=x.shape[-2:], mode="bilinear", align_corners=False)[0, 0]
        cam = cam / cam.max().clamp(min=1e-8)
        return cam.detach().cpu().numpy(), float(logits.detach().softmax(1)[0, cls])


def pick_cases(preds: pd.DataFrame, splits: pd.DataFrame, n: int) -> pd.DataFrame:
    d = preds[(preds["split"] == "test_internal") & (preds["label"] == MALIGNANT) & preds["fst_group"].isin([0, 2])].copy()
    d["correct"] = d[PROB_COLS].to_numpy().argmax(1) == MALIGNANT
    rows = []
    for g in (0, 2):
        for correct in (True, False):
            c = d[(d["fst_group"] == g) & (d["correct"] == correct)]
            rows.append(c.sort_values("p_malignant", ascending=not correct).head(n))
    out = pd.concat(rows)
    return out.merge(splits[["image_id", "relpath", "diagnosis", "fst"]], on="image_id", how="left")


def plot(cases: pd.DataFrame, maps: list, shown: list, n: int, poster: bool) -> None:
    """2 skin groups x (2 correct + 2 missed); each photo above its Grad-CAM overlay."""
    P = poster
    fs_cell, fs_row, fs_grp = (11, 12, 12.5) if P else (8, 9.5, 10)
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": fs_cell, "text.color": TEXT})
    n_col = 2 * n
    fig, axes = plt.subplots(5, n_col, figsize=(2.15 * n_col + 1.0, 10.9) if P else (2.15 * n_col + 0.9, 10.6), gridspec_kw={"hspace": 0.06, "wspace": 0.05, "height_ratios": [1, 1, 0.38 if P else 0.3, 1, 1]})
    for k, (r, m, im) in enumerate(zip(cases.itertuples(), maps, shown)):
        row, col = (0 if r.fst_group == 0 else 3), k % n_col
        a_img, a_cam = axes[row, col], axes[row + 1, col]
        a_img.imshow(im)
        a_cam.imshow(im)
        a_cam.imshow(m, cmap="inferno", alpha=0.5, vmin=0, vmax=1)
        dx = r.diagnosis.replace("-", " ")
        if P:
            a_img.set_title(f"{ABBREV.get(dx, dx)} · FST {r.fst}\nP(malignant) {r.p_malignant:.2f}", fontsize=fs_cell, color=TEXT)
        else:
            a_img.set_title(f"{dx[:24]}\nFST {r.fst} · P(malig.) {r.p_malignant:.2f}", fontsize=8, color=TEXT)
    for a in axes.flat:
        a.set_xticks([]), a.set_yticks([])
        for sp in a.spines.values():
            sp.set_visible(False)
    for row, name in ((0, "FST I–II\n(light)"), (3, "FST V–VI\n(dark)")):
        axes[row, 0].set_ylabel(f"{name}\nphoto", fontsize=fs_row, color=TEXT)
        axes[row + 1, 0].set_ylabel("Grad-CAM", fontsize=fs_row, color=TEXT)
    groups = (("Correct (most confident)", "Missed (least confident)") if P else
              ("Correct: predicted malignant (most confident)", "Incorrect: missed malignant (least confident)"))
    for col0, label in zip((0, n), groups):
        x0, x1 = axes[0, col0].get_position().x0, axes[0, col0 + n - 1].get_position().x1
        fig.text((x0 + x1) / 2, 0.94 if P else 0.955, label, ha="center", fontsize=fs_grp, weight="bold", color=TEXT)
    if not P:
        fig.suptitle("Where the baseline looks when it calls a lesion malignant (internal test)", fontsize=12, weight="bold", y=0.995)
        fig.text(0.5, 0.085, "DINOv2 ViT-S/14 baseline (E1, seed 0). Examples chosen by a fixed rule, not by hand: for each skin group, the 2 malignant\n"
                 "tumors with the highest P(malignant) among correct predictions and the 2 with the lowest among misses. Brighter = more evidence for 'malignant'.",
                 ha="center", va="top", fontsize=8, color=TEXT2)
    figdir = REPO_ROOT / "results" / "figures"
    for ext in ("png", "pdf"):
        fig.savefig(figdir / f"fig4_gradcam{'_poster' if P else ''}.{ext}", dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Wrote {figdir}/fig4_gradcam{'_poster' if P else ''}.{{png,pdf}}")


def plot_wide(cases: pd.DataFrame, maps: list, shown: list, n: int) -> None:
    """Report layout: one row per skin group; each case is a (photo, Grad-CAM) pair; 2n pairs per row."""
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11, "text.color": TEXT})
    n_pair = 2 * n
    # columns: photo, map, spacer, photo, map, ... (spacer between pairs; wider spacer between correct/missed)
    ratios = []
    for k in range(n_pair):
        ratios += [1, 1]
        if k < n_pair - 1:
            ratios.append(0.35 if k == n - 1 else 0.08)
    fig, axes = plt.subplots(2, len(ratios), figsize=(13.5, 4.6), gridspec_kw={"width_ratios": ratios, "wspace": 0.03, "hspace": 0.5})
    col_of = []
    c = 0
    for k in range(n_pair):
        col_of.append(c)
        c += 3 if k < n_pair - 1 else 2
    for a in axes.flat:
        a.set_xticks([]), a.set_yticks([])
        for sp in a.spines.values():
            sp.set_visible(False)
    for c in range(len(ratios)):
        if c not in col_of and c - 1 not in col_of:
            for r in range(2):
                axes[r, c].set_visible(False)
    for k, (r, m, im) in enumerate(zip(cases.itertuples(), maps, shown)):
        row, pair = (0 if r.fst_group == 0 else 1), k % n_pair
        a_img, a_cam = axes[row, col_of[pair]], axes[row, col_of[pair] + 1]
        a_img.imshow(im)
        a_cam.imshow(im)
        a_cam.imshow(m, cmap="inferno", alpha=0.5, vmin=0, vmax=1)
        dx = r.diagnosis.replace("-", " ")
        x0, x1 = a_img.get_position().x0, a_cam.get_position().x1
        y1 = a_img.get_position().y1
        fig.text((x0 + x1) / 2, y1 + 0.012, f"{ABBREV.get(dx, dx)} · FST {r.fst}\nP(malignant) {r.p_malignant:.2f}",
                 ha="center", va="bottom", fontsize=12.5, color=TEXT, linespacing=1.15)
    for row, name in ((0, "FST I–II"), (1, "FST V–VI")):
        axes[row, 0].set_ylabel(name, fontsize=14, color=TEXT)
    for k0, label in ((0, "Correct (most confident)"), (n, "Missed (least confident)")):
        x0, x1 = axes[0, col_of[k0]].get_position().x0, axes[0, col_of[k0 + n - 1] + 1].get_position().x1
        fig.text((x0 + x1) / 2, axes[0, 0].get_position().y1 + 0.13, label, ha="center", fontsize=14, weight="bold", color=TEXT)
    for pair in range(n_pair):
        for j, t in enumerate(("photo", "Grad-CAM")):
            a = axes[1, col_of[pair] + j]
            a.set_xlabel(t, fontsize=12, color=TEXT2)
    figdir = REPO_ROOT / "results" / "figures"
    for ext in ("png", "pdf"):
        fig.savefig(figdir / f"fig4_gradcam_report.{ext}", dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Wrote {figdir}/fig4_gradcam_report.{{png,pdf}}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", default="e1_dinov2_vits14")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n", type=int, default=2, help="images per (skin group x outcome) cell")
    ap.add_argument("--poster", action="store_true", help="also write the poster version")
    ap.add_argument("--report", action="store_true", help="also write the wide report version")
    args = ap.parse_args()

    run_dir = REPO_ROOT / "runs" / args.exp / f"seed{args.seed}"
    cfg = json.loads((run_dir / "config.json").read_text())
    preds = pd.read_csv(REPO_ROOT / "results" / "preds" / f"{args.exp}_seed{args.seed}.csv")
    splits = pd.read_csv(REPO_ROOT / "splits" / "f17kc_test_internal.csv")
    cases = pick_cases(preds, splits, args.n)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model({**cfg, "backbone": cfg["backbone"]})
    model.load_state_dict(torch.load(run_dir / "best.pt", map_location="cpu"))
    model.to(device).eval().float()
    cam = GradCAM(model)
    tf = default_transforms(False, cfg["img_size"])
    view = default_transforms(False, cfg["img_size"]).transforms[:2]  # resize + center crop only, for display

    maps, shown, p_check = [], [], []
    for r in cases.itertuples():
        img = Image.open(REPO_ROOT / "data" / "f17k" / r.relpath).convert("RGB")
        m, p = cam(tf(img).unsqueeze(0).to(device), MALIGNANT)
        for t in view:
            img = t(img)
        maps.append(m)
        shown.append(np.asarray(img))
        p_check.append(p)
    cases["p_malignant_recomputed"] = p_check
    drift = np.abs(cases["p_malignant_recomputed"] - cases["p_malignant"]).max()
    print(f"max |P(malignant) recomputed - saved| = {drift:.4f}")  # fp32 here vs. fp16 at prediction time
    cases.drop(columns=["relpath"]).to_csv(REPO_ROOT / "results" / "fig4_gradcam_cases.csv", index=False, float_format="%.4f")

    for poster in ([False, True] if args.poster else [False]):
        plot(cases, maps, shown, args.n, poster)
    if args.report:
        plot_wide(cases, maps, shown, args.n)
    print(cases[["fst_group", "correct", "diagnosis", "fst", "p_malignant"]].to_string(index=False))


if __name__ == "__main__":
    main()
