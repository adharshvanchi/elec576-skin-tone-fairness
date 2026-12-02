"""Train one configuration with one seed, then save predictions on every split.

Usage:
    python -m src.train --config configs/e0_resnet50.yaml --seed 0
    python -m src.train --config configs/e0_resnet50.yaml --seed 0 --smoke   # 2 tiny epochs

Outputs (runs/ is gitignored, results/ is committed):
    runs/<name>/seed<k>/           TensorBoard events, metrics.csv, best.pt, config.json
    results/preds/<name>_seed<k>.csv   per-image P(class) for val / test_internal / test_external

Decisions (dev-plan.md §2): 3-way label scored by P(malignant); full fine-tune with
a lower backbone LR; checkpoint kept by overall val ROC-AUC, malignant vs. benign.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import timm
import torch
import yaml
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter

from src.data.datasets import SkinImageDataset, default_transforms
from src.data.f17k import BENIGN, LABELS, MALIGNANT

REPO_ROOT = Path(__file__).resolve().parents[1]
EVAL_SPLITS = ["val", "test_internal", "test_external"]

DEFAULTS = {
    "epochs": 20,
    "batch_size": 32,
    "img_size": 224,
    "lr_backbone": 1e-4,
    "lr_head": 1e-3,
    "weight_decay": 0.05,
    "warmup_epochs": 1,
    "grad_clip": 1.0,
    "num_workers": 8,
    "mitigation": "none",
}


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def mal_vs_benign_auc(probs: np.ndarray, labels: np.ndarray) -> float:
    """ROC-AUC of P(malignant) on tumor images only (the DDI-matched task)."""
    keep = np.isin(labels, [MALIGNANT, BENIGN])
    return roc_auc_score(labels[keep] == MALIGNANT, probs[keep, MALIGNANT])


def build_model(cfg: dict) -> torch.nn.Module:
    kwargs = {"img_size": cfg["img_size"]} if "vit" in cfg["backbone"] else {}
    return timm.create_model(cfg["backbone"], pretrained=True, num_classes=len(LABELS), **kwargs)


def param_groups(model: torch.nn.Module, cfg: dict) -> list[dict]:
    head = set(id(p) for p in model.get_classifier().parameters())
    backbone = [p for p in model.parameters() if id(p) not in head]
    return [
        {"params": backbone, "lr": cfg["lr_backbone"]},
        {"params": list(model.get_classifier().parameters()), "lr": cfg["lr_head"]},
    ]


@torch.no_grad()
def predict(model, loader, device) -> np.ndarray:
    model.eval()
    out = []
    for x, *_ in loader:
        with torch.autocast("cuda", dtype=torch.float16):
            out.append(model(x.to(device, non_blocking=True)).float().softmax(1).cpu())
    return torch.cat(out).numpy()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--smoke", action="store_true", help="2 epochs on 256 images per split, outputs under runs/_smoke")
    args = ap.parse_args()

    cfg = {**DEFAULTS, **yaml.safe_load(args.config.read_text()), "seed": args.seed}
    if cfg["mitigation"] != "none":
        raise NotImplementedError(f"mitigation {cfg['mitigation']!r} is added in B4")
    name = ("_smoke/" if args.smoke else "") + cfg["name"]
    run_dir = REPO_ROOT / "runs" / name / f"seed{args.seed}"
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "config.json").write_text(json.dumps(cfg, indent=2))
    set_seed(args.seed)
    device = torch.device("cuda")

    # Data
    img_root = REPO_ROOT / "data" / "f17k"
    dfs = {s: pd.read_csv(REPO_ROOT / "splits" / f"f17kc_{s}.csv") for s in ["train", *EVAL_SPLITS]}
    if args.smoke:
        dfs = {s: d.sample(min(256, len(d)), random_state=0) for s, d in dfs.items()}
        cfg["epochs"] = 2
    g = torch.Generator().manual_seed(args.seed)
    loader_kw = dict(batch_size=cfg["batch_size"], num_workers=cfg["num_workers"], pin_memory=True, persistent_workers=True)
    train_dl = DataLoader(
        SkinImageDataset(dfs["train"], img_root, default_transforms(True, cfg["img_size"])),
        shuffle=True, drop_last=True, generator=g, **loader_kw,
    )
    eval_dls = {
        s: DataLoader(SkinImageDataset(dfs[s], img_root, default_transforms(False, cfg["img_size"])), shuffle=False, **loader_kw)
        for s in EVAL_SPLITS
    }
    val_labels = dfs["val"]["label"].to_numpy()

    # Model, optimizer, schedule (linear warm-up, then cosine to 0)
    model = build_model(cfg).to(device)
    opt = torch.optim.AdamW(param_groups(model, cfg), weight_decay=cfg["weight_decay"])
    steps_per_epoch = len(train_dl)
    total, warmup = cfg["epochs"] * steps_per_epoch, cfg["warmup_epochs"] * steps_per_epoch
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warmup if s < warmup else 0.5 * (1 + math.cos(math.pi * (s - warmup) / max(1, total - warmup)))
    )
    scaler = torch.amp.GradScaler("cuda")
    loss_fn = torch.nn.CrossEntropyLoss()

    writer = SummaryWriter(run_dir)
    log = open(run_dir / "metrics.csv", "w", newline="")
    logw = csv.writer(log)
    logw.writerow(["epoch", "train_loss", "val_auc_mal_vs_benign", "sec"])
    best_auc, best_epoch = -1.0, -1

    for epoch in range(1, cfg["epochs"] + 1):
        model.train()
        t0, losses = time.perf_counter(), []
        for x, y, _grp, _idx in train_dl:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            with torch.autocast("cuda", dtype=torch.float16):
                loss = loss_fn(model(x), y)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["grad_clip"])
            scaler.step(opt)
            scaler.update()
            sched.step()
            losses.append(loss.item())
        if not np.isfinite(np.mean(losses)):
            raise RuntimeError(f"non-finite training loss at epoch {epoch}")

        val_auc = mal_vs_benign_auc(predict(model, eval_dls["val"], device), val_labels)
        sec = time.perf_counter() - t0
        writer.add_scalar("train/loss", np.mean(losses), epoch)
        writer.add_scalar("val/auc_mal_vs_benign", val_auc, epoch)
        logw.writerow([epoch, f"{np.mean(losses):.4f}", f"{val_auc:.4f}", f"{sec:.1f}"])
        log.flush()
        print(f"[{name} seed{args.seed}] epoch {epoch:>2}/{cfg['epochs']}  loss {np.mean(losses):.4f}  val AUC {val_auc:.4f}  ({sec:.0f}s)", flush=True)
        if val_auc > best_auc:
            best_auc, best_epoch = val_auc, epoch
            torch.save(model.state_dict(), run_dir / "best.pt")
    log.close()
    writer.close()

    # Predictions from the best checkpoint on every evaluation split
    model.load_state_dict(torch.load(run_dir / "best.pt", map_location=device))
    rows = []
    for s in EVAL_SPLITS:
        probs = predict(model, eval_dls[s], device)
        d = dfs[s][["image_id", "label", "fst_group", "source"]].copy()
        d.insert(0, "split", s)
        for k, lab in enumerate(LABELS):
            d[f"p_{lab.replace('-', '_')}"] = probs[:, k]
        rows.append(d)
    preds_dir = REPO_ROOT / ("runs/_smoke/preds" if args.smoke else "results/preds")
    preds_dir.mkdir(parents=True, exist_ok=True)
    out = preds_dir / f"{cfg['name']}_seed{args.seed}.csv"
    pd.concat(rows).to_csv(out, index=False, float_format="%.6f")
    summary = {"name": cfg["name"], "seed": args.seed, "best_epoch": best_epoch, "best_val_auc_mal_vs_benign": round(best_auc, 4)}
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    print(f"Best epoch {best_epoch} (val AUC {best_auc:.4f}); wrote {out}")


if __name__ == "__main__":
    main()
