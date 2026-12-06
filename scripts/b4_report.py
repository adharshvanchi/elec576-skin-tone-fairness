"""B4 winner table and Figure 3 (skin-tone gap and overall AUC by method).

Reads results/metrics_summary.csv and results/metrics_vs_ref.csv (from
`python -m src.evaluate`) and writes:
    results/b4_winner_table[_<split>].md
    results/figures/fig3_gap_by_method.{png,pdf}
    results/figures/fig3_gap_by_method_poster.{png,pdf}   (with --poster: larger text for the 48 in poster)

Winner rule (dev-plan.md §0, clarified Dec 2): among the mitigations, the
smallest absolute gap |AUC(I-II) - AUC(V-VI)| (malignant vs. benign) on the
external test (DDI), provided overall AUC drops by no more than 2 points vs. the
E1 baseline. Decided Dec 2: the winner must also have a smaller |gap| than
the baseline; otherwise there is no winner.

Usage:
    python scripts/b4_report.py --poster                       # DDI (primary)
    python scripts/b4_report.py --split test_internal --poster # internal F17k-C test
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
REF = "e1_dinov2_vits14"
METHODS = {  # experiment -> display name, in plot order
    "e1_dinov2_vits14": "Baseline (E1)",
    "e2_color_vits14": "Skin-tone color shift (E2)",
    "e3_balanced_vits14": "Balanced sampling (E3)",
    "e4_gdro_vits14": "Group DRO (E4)",
    "e5_combo_vits14": "Best combination (E5)",
}
POSTER_METHODS = {"e1_dinov2_vits14": "Baseline (E1)", "e2_color_vits14": "Color shift (E2)",
                  "e3_balanced_vits14": "Balanced (E3)", "e4_gdro_vits14": "Group DRO (E4)", "e5_combo_vits14": "Combined (E5)"}
MAX_DROP = 0.02
SERIES, BASE = "#257de0", "#666666"  # palette slot 1; baseline in secondary text grey
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"


def fmt(v, lo, hi, signed=True):
    f = "{:+.3f}" if signed else "{:.3f}"
    return f"{f.format(v)} [{f.format(lo)}, {f.format(hi)}]"


# The winner rule applies to the external test (DDI) only.
RULE_SPLITS = {"ddi"}
TIE_TOL = 0.001  # |gap| changes smaller than this count as ties (Dec 6)


def fig3(S, exps, winner, split, suffix, figdir, poster):
    """Figure 3: two panels sharing the method axis. poster=True: shorter labels and larger text, no in-figure title/footnote."""
    P = poster
    fs, fs_val, fs_title = (11.5, 10, 12) if P else (10, 8.5, 11)
    names = POSTER_METHODS if P else METHODS
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": fs, "text.color": TEXT, "axes.labelcolor": TEXT,
                         "xtick.color": TEXT2, "ytick.color": TEXT, "axes.edgecolor": GRID})
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.6, 0.66 * len(exps) + 1.45) if P else (11, 0.75 * len(exps) + 1.8), sharey=True, gridspec_kw={"wspace": 0.08})
    y = np.arange(len(exps))[::-1]
    for yi, e in zip(y, exps):
        c = BASE if e == REF else SERIES
        for ax, k in ((a1, "gap_mvb"), (a2, "auc_mvb")):
            m, lo, hi = S[e].at[k, "mean"], S[e].at[k, "ci_lo"], S[e].at[k, "ci_hi"]
            ax.plot([lo, hi], [yi, yi], color=c, lw=2, solid_capstyle="round", zorder=2)
            ax.scatter([m], [yi], s=70, color=c, edgecolor="white", linewidth=2, zorder=3)
            ax.annotate(f"{m:+.3f}".replace("-", "\u2212") if k == "gap_mvb" else f"{m:.3f}", (m, yi), xytext=(0, 9), textcoords="offset points",
                        ha="center", fontsize=fs_val, color=TEXT)
        if e == winner:
            a1.annotate("winner" if split in RULE_SPLITS else "smallest |gap|", (S[e].at["gap_mvb", "mean"], yi),
                        xytext=(0, -17), textcoords="offset points", ha="center", va="top", fontsize=fs_val, color=TEXT, weight="bold")
    a1.axvline(0, color=TEXT2, lw=1, ls="--", zorder=1)
    a1.set_xlabel("AUC(I–II) − AUC(V–VI)\n← better on dark skin · worse →" if P else "Gap = AUC(FST I–II) − AUC(FST V–VI)\n← better on darker skin · worse on darker skin →")
    a1.set_title("Skin-tone gap (0 = equal)" if P else "Skin-tone gap (closer to 0 = fairer)", fontsize=fs_title)
    base = S[REF].at["auc_mvb", "mean"]
    a2.axvline(base, color=TEXT2, lw=1, ls="--", zorder=1)
    lo_x = min(S[e].at["auc_mvb", "ci_lo"] for e in exps) - 0.02
    a2.axvspan(lo_x, base - MAX_DROP, color="#f2f2f2", zorder=0)
    a2.text(base - MAX_DROP - 0.002, y.min() - 0.55, "drop > 2 pts:\nnot eligible", ha="right", va="bottom", fontsize=fs_val if P else 8, color=TEXT2)
    a2.set_xlim(lo_x, max(S[e].at["auc_mvb", "ci_hi"] for e in exps) + 0.01)
    a2.set_xlabel("Overall ROC-AUC" if P else "Overall ROC-AUC, malignant vs. benign")
    a2.set_title("Overall AUC (dashed = baseline)" if P else "Overall accuracy (dashed = baseline)", fontsize=fs_title)
    a1.set_yticks(y, [names[e] for e in exps])
    a1.set_ylim(y.min() - 0.7, y.max() + 0.6)
    for ax in (a1, a2):
        ax.grid(axis="x", color=GRID, lw=0.8, zorder=0)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.tick_params(axis="y", length=0)
    name = {"test_internal": "internal F17k-C test", "ddi": "DDI (biopsy-confirmed external test)"}.get(split, split)
    if not P:
        fig.suptitle(f"Mitigations on DINOv2 ViT-S/14, {name}", fontsize=12, weight="bold", y=1.02)
        fig.text(0.5, -0.06 if len(exps) > 3 else -0.1, "Dots: mean of 3 seeds; lines: 95% bootstrap CI.", ha="center", fontsize=8, color=TEXT2)
    for ext in ("png", "pdf"):
        fig.savefig(figdir / f"fig3_gap_by_method{suffix}{'_poster' if P else ''}.{ext}", dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="ddi")
    ap.add_argument("--poster", action="store_true", help="also write a poster version with larger text (*_poster)")
    args = ap.parse_args()

    summ = pd.read_csv(REPO_ROOT / "results" / "metrics_summary.csv")
    diff = pd.read_csv(REPO_ROOT / "results" / "metrics_vs_ref.csv")
    summ, diff = summ[summ["split"] == args.split], diff[diff["split"] == args.split]
    exps = [e for e in METHODS if e in set(summ["exp"])]
    S = {e: summ[summ["exp"] == e].set_index("metric") for e in exps}
    D = {e: diff[diff["exp"] == e].set_index("metric") for e in exps if e != REF}

    # Winner table
    rows, eligible = [], {}
    for e in exps:
        s = S[e]
        row = {
            "Method": METHODS[e],
            "Seeds": int(s.at["auc_mvb", "n_seeds"]),
            "Overall AUC": fmt(s.at["auc_mvb", "mean"], s.at["auc_mvb", "ci_lo"], s.at["auc_mvb", "ci_hi"], signed=False),
            "Gap (I–II − V–VI)": fmt(s.at["gap_mvb", "mean"], s.at["gap_mvb", "ci_lo"], s.at["gap_mvb", "ci_hi"]),
            "Case-mix-adjusted gap": fmt(s.at["gap_mvb_cm", "mean"], s.at["gap_mvb_cm", "ci_lo"], s.at["gap_mvb_cm", "ci_hi"]),
        }
        if e == REF:
            row.update({"Δ overall AUC vs. E1": "—", "Δ |gap| vs. E1": "—", "Eligible (drop ≤ 2 pts)": "—"})
        else:
            d = D[e]
            ok = d.at["auc_mvb", "diff"] >= -MAX_DROP
            eligible[e] = ok
            row.update({
                "Δ overall AUC vs. E1": fmt(d.at["auc_mvb", "diff"], d.at["auc_mvb", "ci_lo"], d.at["auc_mvb", "ci_hi"]),
                "Δ |gap| vs. E1": fmt(d.at["abs_gap_mvb", "diff"], d.at["abs_gap_mvb", "ci_lo"], d.at["abs_gap_mvb", "ci_hi"]),
                "Eligible (drop ≤ 2 pts)": "yes" if ok else "no",
            })
        rows.append(row)
    table = pd.DataFrame(rows)
    cands = [e for e, ok in eligible.items() if ok]
    # Decided Dec 2 (option a): a winner must also have a smaller |gap| than the baseline.
    # Decided Dec 6: a |gap| difference smaller than the reported precision (0.001) is a tie, not a narrowing.
    narrowed = [e for e in cands if D[e].at["abs_gap_mvb", "diff"] <= -TIE_TOL]
    best = min(cands, key=lambda e: abs(S[e].at["gap_mvb", "mean"])) if cands else None
    winner = min(narrowed, key=lambda e: abs(S[e].at["gap_mvb", "mean"])) if narrowed else None

    lines = [f"# B4 results: {args.split}", "",
             "ROC-AUC, malignant vs. benign; mean of seeds with 95% bootstrap CI. Δ columns are paired differences vs. the E1 baseline "
             "(same bootstrap resamples), so a CI excluding 0 means a significant change.", ""]
    lines.append("| " + " | ".join(table.columns) + " |")
    lines.append("|" + "---|" * len(table.columns))
    lines += ["| " + " | ".join(str(v) for v in r) + " |" for r in table.itertuples(index=False)]
    lines.append("")
    if best is not None:
        w = D[best]
        dgap, lo, hi = w.at["abs_gap_mvb", "diff"], w.at["abs_gap_mvb", "ci_lo"], w.at["abs_gap_mvb", "ci_hi"]
        sig = hi < 0 or lo > 0
        head = ("**Smallest |gap| among the fixes (the winner rule applies to DDI only)**" if args.split not in RULE_SPLITS
                else f"**Winner: {METHODS[best]}**") if best == winner else "**No winner: no eligible mitigation narrowed the gap relative to the baseline.** Smallest |gap| among the fixes"
        lines.append(f"{head} ({METHODS[best]}: |gap| {abs(S[best].at['gap_mvb', 'mean']):.3f} vs. baseline {abs(S[REF].at['gap_mvb', 'mean']):.3f}; "
                     f"{'smaller' if dgap < 0 else 'larger'} by {abs(dgap):.3f}, "
                     f"{'statistically significant' if sig else 'not statistically significant'}, Δ |gap| CI {lo:+.3f} to {hi:+.3f}).")
    else:
        lines.append("**No winner:** no mitigation kept overall AUC within 2 points of the baseline.")
    suffix = "" if args.split == "ddi" else f"_{args.split}"
    out = REPO_ROOT / "results" / f"b4_winner_table{suffix}.md"
    out.write_text("\n".join(lines) + "\n")
    print("\n".join(lines))

    figdir = REPO_ROOT / "results" / "figures"
    figdir.mkdir(parents=True, exist_ok=True)
    for poster in ([False, True] if args.poster else [False]):
        fig3(S, exps, winner, args.split, suffix, figdir, poster)
    print(f"Wrote {out} and {figdir}/fig3_gap_by_method{suffix}.{{png,pdf}}")


if __name__ == "__main__":
    main()
