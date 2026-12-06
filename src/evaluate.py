"""Per-skin-type metrics, the fairness gap and bootstrap CIs from saved predictions.

Reads results/preds/<exp>_seed<k>.csv (written by src.train) and writes:
    results/metrics_per_seed.csv   one row per experiment x seed x split x metric
    results/metrics_summary.csv    seed mean, seed SD and 95% bootstrap CI per experiment x split x metric
    results/metrics_vs_ref.csv     paired differences vs. a reference experiment (default E1), with CIs

Metrics (score = P(malignant)):
    auc_mvb[_g]   ROC-AUC malignant vs. benign, tumors only (DDI-matched; primary)
    auc_mvr[_g]   ROC-AUC malignant vs. rest (all images; secondary)
    gap_mvb/_mvr  AUC(FST I-II) - AUC(FST V-VI); positive = worse on dark skin
    auc_mvb_cm_g0/_g2, gap_mvb_cm
                  case-mix-adjusted (direct standardization): tumors restricted to
                  diagnoses present in both FST I-II and V-VI; FST I-II images are
                  weighted so its diagnosis mix matches FST V-VI's (V-VI unweighted)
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
from sklearn.metrics import roc_auc_score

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


def casemix_weights(label: np.ndarray, group: np.ndarray, diagnosis: np.ndarray) -> np.ndarray:
    """Per-image weights for the case-mix-adjusted gap (0 = excluded).

    Support = tumor diagnoses seen in both FST I-II (g0) and V-VI (g2). Within it,
    g2 images get weight 1 and g0 images get p_g2(d) / p_g0(d), so the weighted
    g0 diagnosis mix equals g2's.
    """
    tumor = (label == MALIGNANT) | (label == BENIGN)
    d0 = pd.Series(diagnosis[tumor & (group == 0)]).value_counts(normalize=False)
    d2 = pd.Series(diagnosis[tumor & (group == 2)]).value_counts(normalize=False)
    support = d0.index.intersection(d2.index)
    p0, p2 = d0[support] / d0[support].sum(), d2[support] / d2[support].sum()
    w = np.zeros(len(label))
    for d in support:
        w[tumor & (group == 2) & (diagnosis == d)] = 1.0
        w[tumor & (group == 0) & (diagnosis == d)] = p2[d] / p0[d]
    return w


def weighted_auc(y: np.ndarray, s: np.ndarray, w: np.ndarray) -> float:
    keep = w > 0
    y, s, w = y[keep], s[keep], w[keep]
    if y.all() or not y.any():
        return float("nan")
    return float(roc_auc_score(y, s, sample_weight=w))


def metrics(label: np.ndarray, group: np.ndarray, probs: np.ndarray, cm_w: np.ndarray | None = None) -> dict[str, float]:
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
    if cm_w is not None:
        for g in (0, 2):
            ing = group == g
            m[f"auc_mvb_cm_g{g}"] = weighted_auc(mal[ing], s[ing], cm_w[ing])
        m["gap_mvb_cm"] = m["auc_mvb_cm_g0"] - m["auc_mvb_cm_g2"]
    return m


def bootstrap_indices(label: np.ndarray, group: np.ndarray, n_boot: int, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    strata = [np.flatnonzero((group == g) & (label == c)) for g in np.unique(group) for c in np.unique(label)]
    strata = [s for s in strata if len(s)]
    return np.stack([np.concatenate([rng.choice(s, len(s)) for s in strata]) for _ in range(n_boot)])


def load_diagnoses() -> pd.Series:
    splits = pd.concat(pd.read_csv(f) for f in sorted((REPO_ROOT / "splits").glob("f17kc_*.csv")))
    diag = splits.set_index("image_id")["diagnosis"]
    ddi_meta = REPO_ROOT / "data" / "ddi" / "ddi_metadata.csv"
    if ddi_meta.exists():  # DDI image ids (e.g. 000314.png) never collide with F17k-C ids
        m = pd.read_csv(ddi_meta)
        diag = pd.concat([diag, m.set_index("DDI_file")["disease"]])
    return diag


def load_preds(exp_filter: str | None) -> dict[str, dict[int, pd.DataFrame]]:
    runs: dict[str, dict[int, pd.DataFrame]] = {}
    # results/preds: F17k-C splits (committed). results/preds_ddi: DDI (gitignored, if present).
    for folder in ["preds", "preds_ddi"]:
        for f in sorted((REPO_ROOT / "results" / folder).glob("*_seed*.csv")):
            exp, seed = re.fullmatch(r"(.+)_seed(\d+)", f.stem).groups()
            if exp_filter and exp != exp_filter:
                continue
            prev = runs.setdefault(exp, {}).get(int(seed))
            df = pd.read_csv(f)
            runs[exp][int(seed)] = df if prev is None else pd.concat([prev, df], ignore_index=True)
    return runs


def evaluate(runs: dict[str, dict[int, pd.DataFrame]], n_boot: int) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    per_seed, summary, boots = [], [], {}
    diag = load_diagnoses()
    for exp, seeds in runs.items():
        ref = next(iter(seeds.values()))
        for split in ref["split"].unique():
            # Align every seed on the same image order so resamples are shared.
            base = ref[ref["split"] == split].sort_values("image_id").reset_index(drop=True)
            label, group = base["label"].to_numpy(), base["fst_group"].to_numpy()
            cm_w = casemix_weights(label, group, base["image_id"].map(diag).to_numpy())
            probs = {}
            for seed, df in seeds.items():
                d = df[df["split"] == split].sort_values("image_id").reset_index(drop=True)
                if not d["image_id"].equals(base["image_id"]):
                    raise ValueError(f"{exp} seed {seed} {split}: image sets differ between seeds")
                probs[seed] = d[PROB_COLS].to_numpy()

            idx = bootstrap_indices(label, group, n_boot)
            point = {seed: metrics(label, group, p, cm_w) for seed, p in probs.items()}
            boot = {seed: pd.DataFrame([metrics(label[i], group[i], p[i], cm_w[i]) for i in idx]) for seed, p in probs.items()}
            names = list(next(iter(point.values())))

            for seed in probs:
                for k in names:
                    lo, hi = np.nanpercentile(boot[seed][k], [2.5, 97.5])
                    per_seed.append({"exp": exp, "seed": seed, "split": split, "metric": k, "value": point[seed][k], "ci_lo": lo, "ci_hi": hi})

            mean_boot = sum(boot.values()) / len(boot)
            boots[(exp, split)] = (mean_boot, pd.Series({k: np.mean([point[s][k] for s in probs]) for k in names}))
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
    return pd.DataFrame(per_seed), pd.DataFrame(summary), boots


DIFF_METRICS = ["auc_mvb", "auc_mvb_g0", "auc_mvb_g2", "gap_mvb", "abs_gap_mvb", "gap_mvb_cm", "bal_acc"]


def versus_reference(boots: dict, ref: str) -> pd.DataFrame:
    """Paired differences (experiment - reference) of seed-averaged metrics.

    Every experiment is scored on the same bootstrap resamples (same strata, same
    RNG seed, same image order), so differences are paired and their CIs are
    much tighter than comparing two separate CIs.
    """
    rows = []
    for (exp, split), (mb, pt) in boots.items():
        if exp == ref or (ref, split) not in boots:
            continue
        rb, rp = boots[(ref, split)]
        for k in DIFF_METRICS:
            if k == "abs_gap_mvb":
                d, dp = mb["gap_mvb"].abs() - rb["gap_mvb"].abs(), abs(pt["gap_mvb"]) - abs(rp["gap_mvb"])
            else:
                d, dp = mb[k] - rb[k], pt[k] - rp[k]
            lo, hi = np.nanpercentile(d, [2.5, 97.5])
            rows.append({"exp": exp, "ref": ref, "split": split, "metric": k, "diff": dp, "ci_lo": lo, "ci_hi": hi,
                         "p_boot_two_sided": float(min(1.0, 2 * min((d <= 0).mean(), (d >= 0).mean())))})
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--exp", help="only this experiment name")
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--ref", default="e1_dinov2_vits14", help="reference experiment for paired differences")
    args = ap.parse_args()

    runs = load_preds(args.exp)
    if not runs:
        raise SystemExit("no prediction files in results/preds/")
    per_seed, summary, boots = evaluate(runs, args.n_boot)
    out = REPO_ROOT / "results"
    per_seed.to_csv(out / "metrics_per_seed.csv", index=False, float_format="%.4f")
    summary.to_csv(out / "metrics_summary.csv", index=False, float_format="%.4f")
    if any(e == args.ref for e, _ in boots):
        versus_reference(boots, args.ref).to_csv(out / "metrics_vs_ref.csv", index=False, float_format="%.4f")
        print(f"Wrote {out / 'metrics_vs_ref.csv'} (paired differences vs. {args.ref})")
    print(f"Wrote {out / 'metrics_per_seed.csv'} and {out / 'metrics_summary.csv'}")


if __name__ == "__main__":
    main()
