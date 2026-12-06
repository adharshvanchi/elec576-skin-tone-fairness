"""Score every trained run on DDI (external test only; no training, tuning or selection).

Loads each runs/<name>/seed<k>/best.pt (the checkpoint already chosen on F17k-C
validation AUC) and writes per-image P(class) for DDI to
    results/preds_ddi/<name>_seed<k>.csv
That folder is gitignored: the files hold DDI's per-image labels, which fall under
DDI's no-redistribution agreement. Only aggregate metrics are committed.

Usage:
    python scripts/predict_ddi.py                 # all runs
    python scripts/predict_ddi.py --exp e1_dinov2_vits14
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd
import torch
from torch.utils.data import DataLoader

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src.data.datasets import SkinImageDataset, default_transforms  # noqa: E402
from src.data.ddi import load_ddi  # noqa: E402
from src.data.f17k import LABELS  # noqa: E402
from src.train import build_model, predict  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--exp", help="only this experiment name")
    ap.add_argument("--ddi-root", type=Path, default=REPO_ROOT / "data" / "ddi")
    args = ap.parse_args()

    df = load_ddi(args.ddi_root).reset_index(drop=True)
    print(f"DDI: {len(df)} images; per FST group: {df.fst_group.value_counts().sort_index().to_dict()}; "
          f"malignant: {(df.label_name == 'malignant').sum()}")
    out_dir = REPO_ROOT / "results" / "preds_ddi"
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda")

    runs = sorted(REPO_ROOT.glob("runs/*/seed*/best.pt"))
    runs = [r for r in runs if not r.parts[-3].startswith("_") and (not args.exp or r.parts[-3] == args.exp)]
    for ckpt in runs:
        cfg = json.loads((ckpt.parent / "config.json").read_text())
        name, seed = cfg["name"], cfg["seed"]
        # pretrained=True in build_model only sets the architecture; all weights come from best.pt.
        model = build_model(cfg).to(device)
        model.load_state_dict(torch.load(ckpt, map_location=device))
        dl = DataLoader(SkinImageDataset(df, args.ddi_root, default_transforms(False, cfg["img_size"])),
                        batch_size=64, shuffle=False, num_workers=8, pin_memory=True)
        probs = predict(model, dl, device)
        d = df[["image_id", "label", "fst_group", "source"]].copy()
        d.insert(0, "split", "ddi")
        for k, lab in enumerate(LABELS):
            d[f"p_{lab.replace('-', '_')}"] = probs[:, k]
        d.to_csv(out_dir / f"{name}_seed{seed}.csv", index=False, float_format="%.6f")
        print(f"{name} seed{seed}: wrote {len(d)} rows")
        del model
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
