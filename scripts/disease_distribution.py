"""Malignant diagnosis mix by skin group: F17k-C training split vs. DDI (counts only).

Supports the disease-mix argument: how many examples of each cancer family the
model saw on each skin type in training, compared with what it is tested on in
DDI. Reads the training split and DDI metadata; writes aggregate counts only to
results/disease_distribution.md (no per-image DDI data).

Usage:
    python scripts/disease_distribution.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src.data.ddi import load_ddi  # noqa: E402

FAMILIES = ["Mycosis fungoides", "Kaposi sarcoma", "Squamous cell carcinoma", "Basal cell carcinoma",
            "Melanoma", "Actinic keratosis", "Other"]
GROUPS = {0: "I–II", 2: "V–VI"}


def family(dx: str) -> str:
    d = dx.lower().replace("-", " ")
    if d == "mycosis fungoides":
        return "Mycosis fungoides"
    if "kaposi" in d:
        return "Kaposi sarcoma"
    if d.startswith("squamous cell carcinoma"):
        return "Squamous cell carcinoma"
    if "basal cell carcinoma" in d:
        return "Basal cell carcinoma"
    if "melanoma" in d or d == "lentigo maligna":
        return "Melanoma"
    if d == "actinic keratosis":
        return "Actinic keratosis"
    return "Other"


def counts(df: pd.DataFrame) -> pd.DataFrame:
    df = df[df.fst_group.isin(GROUPS)].assign(fam=lambda x: x.diagnosis.map(family))
    return pd.crosstab(df.fam, df.fst_group).reindex(index=FAMILIES, columns=list(GROUPS), fill_value=0)


def main() -> None:
    tr = pd.read_csv(REPO_ROOT / "splits" / "f17kc_train.csv")
    tr = tr[tr.label == 2]
    ddi = load_ddi(REPO_ROOT / "data" / "ddi")
    ddi = ddi[ddi.label == 2]
    t, d = counts(tr), counts(ddi)

    def cell(tab, f, g):
        n, tot = int(tab.at[f, g]), int(tab[g].sum())
        return f"{n} ({100 * n / tot:.0f}%)"

    lines = ["# Malignant diagnosis mix by skin group: F17k-C training vs. DDI", "",
             "Counts of malignant images (% of that skin group's malignancies). Aggregates only.", "",
             "| Cancer family | Train I–II | Train V–VI | DDI I–II | DDI V–VI |", "|---|---|---|---|---|"]
    for f in FAMILIES:
        lines.append(f"| {f} | " + " | ".join(cell(tab, f, g) for tab in (t, d) for g in GROUPS) + " |")
    lines.append("| **Total** | " + " | ".join(str(int(tab[g].sum())) for tab in (t, d) for g in GROUPS) + " |")
    out = REPO_ROOT / "results" / "disease_distribution.md"
    out.write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
