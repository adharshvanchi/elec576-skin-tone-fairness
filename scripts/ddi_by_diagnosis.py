"""Per-diagnosis breakdown of the DDI skin-tone gap (evaluation only; no training or tuning).

A single DDI diagnosis is either all malignant or all benign, so AUC cannot be
computed within one diagnosis. Instead:

1. Family AUC: each family of malignant diagnoses (mycosis fungoides, squamous
   cell, melanoma, basal cell, other) is scored against ALL benign tumors of the
   same skin group (FST I-II or V-VI). It answers "how well does the model rank
   this kind of cancer above benign lesions on this skin type?"
2. Gap without mycosis fungoides: the usual malignant-vs-benign gap, recomputed
   with mycosis fungoides removed from both groups, for every method.

Scores are P(malignant) averaged over each method's 3 seeds' AUCs; 95% CIs from
1,000 bootstrap resamples of images (stratified by group and label), the same
resample used for every seed. Reads gitignored per-image DDI predictions and
writes only aggregate numbers to results/ddi_by_diagnosis.md.

Usage:
    python scripts/ddi_by_diagnosis.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src.evaluate import load_diagnoses  # noqa: E402

N_BOOT = 1000
EXPS = {"e1_dinov2_vits14": "Baseline (E1)", "e2_color_vits14": "Color shift (E2)",
        "e3_balanced_vits14": "Balanced sampling (E3)", "e4_gdro_vits14": "Group DRO (E4)"}
GROUPS = {0: "FST I–II", 2: "FST V–VI"}


def family(dx: str) -> str:
    if dx == "mycosis-fungoides":
        return "Mycosis fungoides"
    if dx.startswith("squamous-cell-carcinoma"):
        return "Squamous cell carcinoma"
    if "melanoma" in dx:
        return "Melanoma"
    if dx.startswith("basal-cell-carcinoma"):
        return "Basal cell carcinoma"
    return "Other malignant"


def load(exp: str, dx: dict) -> list[pd.DataFrame]:
    out = []
    for s in range(3):
        d = pd.read_csv(REPO_ROOT / "results" / "preds_ddi" / f"{exp}_seed{s}.csv")
        d = d[(d.label > 0) & d.fst_group.isin([0, 2])].sort_values("image_id").reset_index(drop=True)
        d["dx"] = d.image_id.map(dx)
        d["family"] = np.where(d.label == 2, d.dx.map(family), "Benign")
        out.append(d)
    return out


def auc(y, s):
    return float("nan") if y.all() or not y.any() else roc_auc_score(y, s)


def mean_auc(seeds, mask):
    return float(np.mean([auc((d.label[mask] == 2).to_numpy(), d.p_malignant[mask].to_numpy()) for d in seeds]))


def boot_idx(d: pd.DataFrame, rng) -> np.ndarray:
    idx = [rng.choice(g.index.to_numpy(), len(g)) for _, g in d.groupby(["fst_group", "label"])]
    return np.concatenate(idx)


def main() -> None:
    dx = load_diagnoses()
    rng = np.random.default_rng(0)
    seeds = {e: load(e, dx) for e in EXPS}
    base = seeds["e1_dinov2_vits14"][0]
    boots = [boot_idx(base, rng) for _ in range(N_BOOT)]

    def stat_ci(exp, fn):
        point = fn(seeds[exp])
        bs = [fn([d.loc[b].reset_index(drop=True) for d in seeds[exp]]) for b in boots]
        lo, hi = np.nanpercentile(bs, [2.5, 97.5])
        return point, lo, hi

    lines = ["# DDI skin-tone gap by diagnosis (malignant vs. benign ROC-AUC)", "",
             "Evaluation only. Mean of 3 seeds; 95% bootstrap CIs (1,000 resamples, stratified by skin group and label). "
             "Per-image DDI data are not redistributed; this file holds aggregates only.", "",
             "## 1. Each cancer family vs. all benign tumors of the same skin group (baseline E1)", "",
             "| Malignant family | n (I–II / V–VI) | AUC FST I–II | AUC FST V–VI |", "|---|---|---|---|"]
    fams = ["Mycosis fungoides", "Squamous cell carcinoma", "Melanoma", "Basal cell carcinoma", "Other malignant"]
    for f in fams:
        n = [int(((base.family == f) & (base.fst_group == g)).sum()) for g in GROUPS]
        cells = []
        for g, k in zip(GROUPS, n):
            if k < 5:
                cells.append(f"— (n={k})")
                continue
            fn = lambda S, g=g, f=f: mean_auc(S, (S[0].fst_group == g) & S[0].family.isin([f, "Benign"]))
            p, lo, hi = stat_ci("e1_dinov2_vits14", fn)
            cells.append(f"{p:.2f} [{lo:.2f}, {hi:.2f}]")
        lines.append(f"| {f} | {n[0]} / {n[1]} | " + " | ".join(cells) + " |")
    nb = [int(((base.family == "Benign") & (base.fst_group == g)).sum()) for g in GROUPS]
    lines += ["", f"Benign tumors: {nb[0]} (I–II) / {nb[1]} (V–VI). Families with fewer than 5 cases in a group are not scored.", "",
              "## 2. Gap with and without mycosis fungoides, every method", "",
              "| Method | Gap, all cancers | Gap without mycosis fungoides | AUC V–VI without MF |", "|---|---|---|---|"]
    for e, name in EXPS.items():
        def gap(S, drop_mf):
            keep = ~(S[0].family == "Mycosis fungoides") if drop_mf else pd.Series(True, index=S[0].index)
            return mean_auc(S, keep & (S[0].fst_group == 0)) - mean_auc(S, keep & (S[0].fst_group == 2))
        a = stat_ci(e, lambda S: gap(S, False))
        b = stat_ci(e, lambda S: gap(S, True))
        c = stat_ci(e, lambda S: mean_auc(S, ~(S[0].family == "Mycosis fungoides") & (S[0].fst_group == 2)))
        lines.append(f"| {name} | {a[0]:+.3f} [{a[1]:+.3f}, {a[2]:+.3f}] | {b[0]:+.3f} [{b[1]:+.3f}, {b[2]:+.3f}] | "
                     f"{c[0]:.3f} [{c[1]:.3f}, {c[2]:.3f}] |")
    out = REPO_ROOT / "results" / "ddi_by_diagnosis.md"
    out.write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
