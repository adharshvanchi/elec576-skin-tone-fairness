"""DDI (Diverse Dermatology Images) loader. External test only.

DDI is under a no-redistribution research agreement: images live only in
data/ddi/ (gitignored) and are never used for training, tuning, threshold
selection or early stopping.

Expected layout once access is granted (verify against the actual download):
    data/ddi/ddi_metadata.csv   columns include DDI_file, skin_tone (12/34/56), malignant, disease
    data/ddi/images/<DDI_file>
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from .f17k import BENIGN, LABELS, MALIGNANT

_SKIN_TONE_TO_GROUP = {12: 0, 34: 1, 56: 2}  # same ids as f17k.FST_GROUPS
REQUIRED = {"DDI_file", "skin_tone", "malignant"}


def load_ddi(root: Path, image_dir: str = "images") -> pd.DataFrame:
    """Return DDI rows in the same schema as the F17k-C split CSVs (label is benign or malignant)."""
    root = Path(root)
    meta = pd.read_csv(root / "ddi_metadata.csv")
    missing = REQUIRED - set(meta.columns)
    if missing:
        raise ValueError(f"DDI metadata is missing columns {missing}; found {list(meta.columns)}")
    malignant = meta["malignant"].astype(str).str.lower().isin(["true", "1"])
    df = pd.DataFrame(
        {
            "image_id": meta["DDI_file"],
            "relpath": image_dir + "/" + meta["DDI_file"],
            "diagnosis": meta.get("disease"),
            "label": malignant.map({True: MALIGNANT, False: BENIGN}),
            "fst_group": meta["skin_tone"].astype(int).map(_SKIN_TONE_TO_GROUP),
            "source": "ddi",
            "split": "ddi",
        }
    )
    df["label_name"] = df["label"].map(LABELS.__getitem__)
    if df["fst_group"].isna().any():
        raise ValueError(f"unexpected skin_tone values: {sorted(meta['skin_tone'].unique())}")
    return df
