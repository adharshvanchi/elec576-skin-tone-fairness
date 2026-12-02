"""Per-skin-type metrics, the fairness gap and bootstrap CIs from saved predictions.

Reads results/preds/<exp>_seed<k>.csv (written by src.train) and writes:
    results/metrics_per_seed.csv   one row per experiment x seed x split x metric
    results/metrics_summary.csv    seed mean, seed SD and 95% bootstrap CI per experiment x split x metric

Metrics (score = P(malignant)):
    auc_mvb[_g]   ROC-AUC malignant vs. benign, tumors only (DDI-matched; primary)
    auc_mvr[_g]   ROC-AUC malignant vs. rest (all images; secondary)
    gap_mvb/_mvr  AUC(FST I-II) - AUC(FST V-VI); positive = worse on dark skin
    bal_acc       3-way balanced accuracy (argmax; no threshold tuning)
Groups g: 0 = I-II, 1 = III-IV, 2 = V-VI.

Bootstrap: resample images with replacement within each (FST group x label)
stratum, so every resample keeps the same class counts per group. For the
summary, all seeds are scored on the same resamples and averaged, so the CI
reflects test-set noise of the seed-averaged metric; the seed SD is reported
separately as training noise.

Usage:
    python -m src.evaluate                       # all experiments in results/preds
    python -m src.evaluate --exp e0_resnet50 --n-boot 1000
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata

from src.data.f17k import BENIGN, FST_GROUPS, MALIGNANT

REPO_ROOT = Path(__file__).resolve().parents[1]
PROB_COLS = ["p_non_neoplastic", "p_benign", "p_malignant"]


def auc(y: np.ndarray, s: np.ndarray) -> float:
    """Rank-based ROC-AUC (ties averaged); nan if one class is absent."""
    n1 = int(y.sum())
    n0 = len(y) - n1
    if n1 == 0 or n0 == 0:
        return float("nan")
    r = rankdata(s)
    return float((r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def balanced_acc(y: np.ndarray, pred: np.ndarray) -> float:
    return float(np.mean([np.mean(pred[y == c] == c) for c in np.unique(y)]))


def metrics(label: np.ndarray, group: np.ndarray, probs: np.ndarray) -> dict[str, float]:
    s = probs[:, MALIGNANT]
    mal = label == MALIGNANT
    tumor = (label == MALIGNANT) | (label == BENIGN)
    m = {
        "auc_mvb": auc(mal[tumor], s[tumor]),
        "auc_mvr": auc(mal, s),
        "bal_acc": balanced_acc(label, probs.argmax(1)),
    }
    for g in range(len(FST_GROUPS)):
        ing = group == g
        m[f"auc_mvb_g{g}"] = auc(mal[tumor & ing], s[tumor & ing])
        m[f"auc_mvr_g{g}"] = auc(mal[ing], s[ing])
    m["gap_mvb"] = m["auc_mvb_g0"] - m["auc_mvb_g2"]
    m["gap_mvr"] = m["auc_mvr_g0"] - m["auc_mvr_g2"]
    return m


def bootstrap_indices(label: np.ndarray, group: np.ndarray, n_boot: int, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    strata = [np.flatnonzero((group == g) & (label == c)) for g in np.unique(group) for c in np.unique(label)]
    strata = [s for s in strata if len(s)]
    return np.stack([np.concatenate([rng.choice(s, len(s)) for s in strata]) for _ in range(n_boot)])


def load_preds(exp_filter: str | None) -> dict[str, dict[int, pd.DataFrame]]:
    runs: dict[str, dict[int, pd.DataFrame]] = {}
    for f in sorted((REPO_ROOT / "results" / "preds").glob("*_seed*.csv")):
        exp, seed = re.fullmatch(r"(.+)_seed(\d+)", f.stem).groups()
        if exp_filter and exp != exp_filter:
            continue
        runs.setdefault(exp, {})[int(seed)] = pd.read_csv(f)
    return runs


def evaluate(runs: dict[str, dict[int, pd.DataFrame]], n_boot: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    per_seed, summary = [], []
    for exp, seeds in runs.items():
        ref = next(iter(seeds.values()))
        for split in ref["split"].unique():
            # Align every seed on the same image order so resamples are shared.
            base = ref[ref["split"] == split].sort_values("image_id").reset_index(drop=True)
            label, group = base["label"].to_numpy(), base["fst_group"].to_numpy()
            probs = {}
            for seed, df in seeds.items():
                d = df[df["split"] == split].sort_values("image_id").reset_index(drop=True)
                if not d["image_id"].equals(base["image_id"]):
                    raise ValueError(f"{exp} seed {seed} {split}: image sets differ between seeds")
                probs[seed] = d[PROB_COLS].to_numpy()

            idx = bootstrap_indices(label, group, n_boot)
            point = {seed: metrics(label, group, p) for seed, p in probs.items()}
            boot = {seed: pd.DataFrame([metrics(label[i], group[i], p[i]) for i in idx]) for seed, p in probs.items()}
            names = list(next(iter(point.values())))

            for seed in probs:
                for k in names:
                    lo, hi = np.nanpercentile(boot[seed][k], [2.5, 97.5])
                    per_seed.append({"exp": exp, "seed": seed, "split": split, "metric": k, "value": point[seed][k], "ci_lo": lo, "ci_hi": hi})

            mean_boot = sum(boot.values()) / len(boot)
            for k in names:
                vals = np.array([point[s][k] for s in probs])
                lo, hi = np.nanpercentile(mean_boot[k], [2.5, 97.5])
                summary.append({
                    "exp": exp, "split": split, "metric": k, "n_seeds": len(vals),
                    "mean": vals.mean(), "seed_sd": vals.std(ddof=1) if len(vals) > 1 else float("nan"),
                    "ci_lo": lo, "ci_hi": hi,
                })
            print(f"{exp:<22} {split:<14} seeds={len(probs)}  AUC m-v-b {np.mean([point[s]['auc_mvb'] for s in probs]):.3f}  "
                  f"gap {np.mean([point[s]['gap_mvb'] for s in probs]):+.3f}")
    return pd.DataFrame(per_seed), pd.DataFrame(summary)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--exp", help="only this experiment name")
    ap.add_argument("--n-boot", type=int, default=1000)
    args = ap.parse_args()

    runs = load_preds(args.exp)
    if not runs:
        raise SystemExit("no prediction files in results/preds/")
    per_seed, summary = evaluate(runs, args.n_boot)
    out = REPO_ROOT / "results"
    per_seed.to_csv(out / "metrics_per_seed.csv", index=False, float_format="%.4f")
    summary.to_csv(out / "metrics_summary.csv", index=False, float_format="%.4f")
    print(f"Wrote {out / 'metrics_per_seed.csv'} and {out / 'metrics_summary.csv'}")


if __name__ == "__main__":
    main()
