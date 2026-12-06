"""B5 quantitative check: how much Grad-CAM evidence falls in the image center, by skin type.

For every malignant tumor in DDI (the external test) with FST I-II or V-VI,
computes the Grad-CAM map for P(malignant) (same model and method as Figure 4)
and the share of the map's total mass inside the central square covering half
the image area (side 224/sqrt(2) ~ 158 px). A map spread evenly over the image
scores 0.5; higher = more focused on the center, where clinical photos usually
frame the lesion. There are no lesion masks, so this is a proxy for "looks at
the lesion", not a measurement of it.

Writes results/preds_ddi/gradcam_center_mass.csv (one row per image; gitignored,
since it holds DDI labels) and results/gradcam_center_summary.md (group means,
95% bootstrap CIs, difference).

Usage:
    python scripts/gradcam_center.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from fig_gradcam import PROB_COLS, GradCAM  # noqa: E402
from src.data.datasets import default_transforms  # noqa: E402
from src.data.ddi import load_ddi  # noqa: E402
from src.data.f17k import MALIGNANT  # noqa: E402
from src.train import build_model  # noqa: E402

EXP, SEED, N_BOOT = "e1_dinov2_vits14", 0, 2000


def center_share(cam: np.ndarray) -> float:
    h, w = cam.shape
    side = int(round(h / np.sqrt(2)))
    t, l = (h - side) // 2, (w - side) // 2
    total = cam.sum()
    return float(cam[t:t + side, l:l + side].sum() / total) if total > 0 else float("nan")


def boot_ci(x: np.ndarray, rng) -> tuple[float, float]:
    m = [rng.choice(x, len(x)).mean() for _ in range(N_BOOT)]
    return tuple(np.percentile(m, [2.5, 97.5]))


def main() -> None:
    run_dir = REPO_ROOT / "runs" / EXP / f"seed{SEED}"
    cfg = json.loads((run_dir / "config.json").read_text())
    ddi_root = REPO_ROOT / "data" / "ddi"
    preds = pd.read_csv(REPO_ROOT / "results" / "preds_ddi" / f"{EXP}_seed{SEED}.csv")
    meta = load_ddi(ddi_root)
    d = preds[(preds["label"] == MALIGNANT) & preds["fst_group"].isin([0, 2])].copy()
    d["correct"] = d[PROB_COLS].to_numpy().argmax(1) == MALIGNANT
    d = d.merge(meta[["image_id", "relpath", "diagnosis"]], on="image_id", how="left")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model(cfg)
    model.load_state_dict(torch.load(run_dir / "best.pt", map_location="cpu"))
    model.to(device).eval().float()
    cam = GradCAM(model)
    tf = default_transforms(False, cfg["img_size"])

    shares = []
    for r in d.itertuples():
        m, _ = cam(tf(Image.open(ddi_root / r.relpath).convert("RGB")).unsqueeze(0).to(device), MALIGNANT)
        shares.append(center_share(m))
    d["center_share"] = shares
    d.drop(columns=["relpath"]).to_csv(REPO_ROOT / "results" / "preds_ddi" / "gradcam_center_mass.csv", index=False, float_format="%.4f")

    rng = np.random.default_rng(0)
    name = {0: "FST I–II", 2: "FST V–VI"}
    lines = ["# Grad-CAM center share by skin type (DDI malignant tumors, E1 seed 0)", "",
             "Share of Grad-CAM mass in the central square covering half the image (0.5 = spread evenly). "
             "Mean with 95% bootstrap CI.", "",
             "| Subset | FST I–II | FST V–VI | Difference (I–II − V–VI) |", "|---|---|---|---|"]
    for label, mask in (("All malignant", np.ones(len(d), bool)), ("Correct (predicted malignant)", d["correct"].to_numpy()),
                        ("Missed", ~d["correct"].to_numpy())):
        cells, xs = [], {}
        for g in (0, 2):
            x = d.loc[mask & (d["fst_group"] == g).to_numpy(), "center_share"].dropna().to_numpy()
            xs[g] = x
            lo, hi = boot_ci(x, rng)
            cells.append(f"{x.mean():.3f} [{lo:.3f}, {hi:.3f}] (n={len(x)})")
        diff = [rng.choice(xs[0], len(xs[0])).mean() - rng.choice(xs[2], len(xs[2])).mean() for _ in range(N_BOOT)]
        lo, hi = np.percentile(diff, [2.5, 97.5])
        cells.append(f"{xs[0].mean() - xs[2].mean():+.3f} [{lo:+.3f}, {hi:+.3f}]")
        lines.append(f"| {label} | " + " | ".join(cells) + " |")
    out = REPO_ROOT / "results" / "gradcam_center_summary.md"
    out.write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
