"""Build the F17k-C split CSVs and the split-statistics table.

Downloads the pinned F17k-C metadata CSV into data/meta/ (if missing), checks
its md5, applies the Dec 1 decisions (see src/data/f17k.py) and writes:
    splits/f17kc_{train,val,test_internal,test_external}.csv
    results/split_stats.csv  and  results/split_stats.md

Usage:
    python scripts/make_splits.py
"""

from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src.data.f17k import SPLITS, fetch_metadata, load_f17kc, split_stats  # noqa: E402

COLUMNS = ["image_id", "relpath", "diagnosis", "label", "label_name", "fst", "fst_group", "fst_group_name", "source", "f17kc_partition"]


def main() -> None:
    csv = fetch_metadata(REPO_ROOT / "data" / "meta" / "f17kc_split.csv")
    df = load_f17kc(csv)

    out = REPO_ROOT / "splits"
    out.mkdir(exist_ok=True)
    for name in SPLITS:
        part = df[df["split"] == name].sort_values("image_id")
        part[COLUMNS].to_csv(out / f"f17kc_{name}.csv", index=False)

    stats = split_stats(df)
    (REPO_ROOT / "results").mkdir(exist_ok=True)
    stats.to_csv(REPO_ROOT / "results" / "split_stats.csv")
    md = ["| Split | Label | " + " | ".join(stats.columns) + " |", "|---|---|" + "---:|" * len(stats.columns)]
    md += [f"| {s} | {l} | " + " | ".join(str(v) for v in row) + " |" for (s, l), row in stats.iterrows()]
    dropped = ", ".join(f"{k}: {v}" for k, v in df.attrs["dropped"].items())
    md.append(f"\nDropped before splitting: {dropped}.")
    (REPO_ROOT / "results" / "split_stats.md").write_text("\n".join(md) + "\n")

    print(stats.to_string())
    print(f"\nKept {len(df)} images; dropped {dropped}.")
    print(f"Wrote splits/f17kc_*.csv and results/split_stats.{{csv,md}}")


if __name__ == "__main__":
    main()
