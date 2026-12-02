"""Train one configuration with one seed, then save predictions on every split.

Usage:
    python -m src.train --config configs/e0_resnet50.yaml --seed 0
    python -m src.train --config configs/e0_resnet50.yaml --seed 0 --smoke   # 2 tiny epochs

Outputs (runs/ is gitignored, results/ is committed):
    runs/<name>/seed<k>/           TensorBoard events, metrics.csv, best.pt, config.json
    results/preds/<name>_seed<k>.csv   per-image P(class) for val / test_internal / test_external

Decisions (dev-plan.md §2): 3-way label scored by P(malignant); full fine-tune with
a lower backbone LR; checkpoint kept by overall val ROC-AUC, malignant vs. benign.
B4 mitigations (config key `mitigation`, a list): color (E2 skin-tone shift), balanced
(E3 sampling over FST group x label), gdro (E4 Group DRO over the same 9 groups).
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
    "mitigation": [],  # any of: color, balanced, gdro (a list, so E5 can combine them)
    "skin_tone_p": 0.5,
    "gdro_eta": 0.01,
}

MITIGATIONS = {"color", "balanced", "gdro"}
N_GROUPS = 9  # Group id = fst_group * 3 + label (FST group x label), decided Dec 2


def group_ids(fst_group: torch.Tensor, label: torch.Tensor) -> torch.Tensor:
    return fst_group * len(LABELS) + label


class GroupDROLoss:
    """Online Group DRO (Sagawa et al. 2020, Algorithm 1).

    Keeps a weight q_g per group; each step, q_g *= exp(eta * mean loss of group g)
    for the groups in the batch, then q is renormalized and the loss is
    sum_g q_g * (mean loss of group g). Groups with high loss get more weight.
    """

    def __init__(self, n_groups: int, eta: float, device):
        self.q = torch.full((n_groups,), 1.0 / n_groups, device=device)
        self.eta = eta

    def __call__(self, per_sample_loss: torch.Tensor, g: torch.Tensor) -> torch.Tensor:
        counts = torch.bincount(g, minlength=len(self.q)).float()
        sums = torch.zeros_like(self.q).index_add_(0, g, per_sample_loss.float())
        present = counts > 0
        group_loss = torch.where(present, sums / counts.clamp(min=1), torch.zeros_like(sums))
        with torch.no_grad():
            self.q *= torch.exp(self.eta * group_loss.detach() * present)
            self.q /= self.q.sum()
        return (self.q * group_loss).sum()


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
    mit = set([cfg["mitigation"]] if isinstance(cfg["mitigation"], str) else cfg["mitigation"]) - {"none"}
    if mit - MITIGATIONS:
        raise ValueError(f"unknown mitigation(s): {mit - MITIGATIONS}")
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
    train_ds = SkinImageDataset(
        dfs["train"], img_root, default_transforms(True, cfg["img_size"], cfg["skin_tone_p"] if "color" in mit else 0.0)
    )
    if "balanced" in mit:
        # Each (FST group x label) cell is drawn equally often; epoch length unchanged.
        gid = group_ids(train_ds.groups, train_ds.labels)
        weights = 1.0 / torch.bincount(gid, minlength=N_GROUPS).float()[gid]
        sampler = torch.utils.data.WeightedRandomSampler(weights.double(), len(train_ds), replacement=True, generator=g)
        train_dl = DataLoader(train_ds, sampler=sampler, drop_last=True, **loader_kw)
    else:
        train_dl = DataLoader(train_ds, shuffle=True, drop_last=True, generator=g, **loader_kw)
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
    loss_fn = torch.nn.CrossEntropyLoss(reduction="none")
    gdro = GroupDROLoss(N_GROUPS, cfg["gdro_eta"], device) if "gdro" in mit else None

    writer = SummaryWriter(run_dir)
    log = open(run_dir / "metrics.csv", "w", newline="")
    logw = csv.writer(log)
    logw.writerow(["epoch", "train_loss", "val_auc_mal_vs_benign", "sec"])
    best_auc, best_epoch = -1.0, -1

    for epoch in range(1, cfg["epochs"] + 1):
        model.train()
        t0, losses = time.perf_counter(), []
        for x, y, grp, _idx in train_dl:
            x, y, grp = x.to(device, non_blocking=True), y.to(device, non_blocking=True), grp.to(device, non_blocking=True)
            with torch.autocast("cuda", dtype=torch.float16):
                per_sample = loss_fn(model(x), y)
            loss = gdro(per_sample, group_ids(grp, y)) if gdro is not None else per_sample.float().mean()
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
        if gdro is not None:
            for k, qk in enumerate(gdro.q.tolist()):
                writer.add_scalar(f"gdro_q/fst{k // 3}_{LABELS[k % 3]}", qk, epoch)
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
    summary = {"name": cfg["name"], "seed": args.seed, "mitigation": sorted(mit), "best_epoch": best_epoch, "best_val_auc_mal_vs_benign": round(best_auc, 4)}
    if gdro is not None:
        summary["gdro_final_q"] = [round(v, 4) for v in gdro.q.tolist()]
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    print(f"Best epoch {best_epoch} (val AUC {best_auc:.4f}); wrote {out}")


if __name__ == "__main__":
    main()
