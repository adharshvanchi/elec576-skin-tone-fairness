"""Fitzpatrick17k-C metadata: download, label/skin-type mapping and splits.

Decisions (dev-plan.md §2, Dec 1):
- Training label is 3-way (non-neoplastic / benign / malignant); the model's
  score is P(malignant).
- Images with unknown Fitzpatrick skin type (fst == 0) are dropped.
- Only images from one of F17k-C's two source websites (DermaAmin) are used;
  the other site's images are not used. Train / val / test keep F17k-C's own
  partition column (its duplicate-aware split).
- External test = DDI (src/data/ddi.py).
"""

from __future__ import annotations

import hashlib
import urllib.request
from pathlib import Path

import pandas as pd

# Fitzpatrick17k-C.csv, identical to Zenodo 10.5281/zenodo.12739457 (same md5),
# fetched from the authors' GitHub repo at a pinned commit.
F17KC_COMMIT = "ac655ac5a5b93264c57d69d6d520778d915bfc89"
F17KC_URL = (
    "https://raw.githubusercontent.com/kakumarabhishek/Corrected-Skin-Image-Datasets/"
    f"{F17KC_COMMIT}/Fitzpatrick17k/Fitzpatrick17k_Analysis/DatasetSplits/"
    "SimThresh_T_A2_T_0.99_0.70_FC_T_KeepOne_Out_T_OutThresh_None_0FST_F.csv"
)
F17KC_MD5 = "028e4fc67f64526b264a92d5b0e57909"

LABELS = ["non-neoplastic", "benign", "malignant"]  # index = class id
MALIGNANT = LABELS.index("malignant")
BENIGN = LABELS.index("benign")

FST_GROUPS = ["I-II", "III-IV", "V-VI"]  # index = group id (matches DDI's 12 / 34 / 56)
_FST_TO_GROUP = {1: 0, 2: 0, 3: 1, 4: 1, 5: 2, 6: 2}

USED_SITE = "www.dermaamin.com"  # the one F17k-C source website used (Dec 6)
SPLITS = ["train", "val", "test_internal"]


def md5(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def fetch_metadata(dest: Path) -> Path:
    """Download the F17k-C CSV (if missing) and verify its checksum."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    if not dest.exists():
        urllib.request.urlretrieve(F17KC_URL, dest)
    got = md5(dest)
    if got != F17KC_MD5:
        raise ValueError(f"{dest}: md5 {got} != expected {F17KC_MD5}")
    return dest


def load_f17kc(csv_path: Path) -> pd.DataFrame:
    """Return one tidy row per usable image, with a `split` column.

    Columns: image_id, relpath, filename, diagnosis, label, label_name,
    fst, fst_group, fst_group_name, source, f17kc_partition, split.
    """
    raw = pd.read_csv(csv_path)
    df = pd.DataFrame(
        {
            "image_id": raw["md5hash"],
            "relpath": raw["filepath"],  # path inside the F17k-C renamed archive
            "filename": raw["new_img_name"],
            "diagnosis": raw["label"],
            "label_name": raw["three_partition_label"],
            "fst": raw["fst"].astype(int),
            "site": raw["url"].str.extract(r"https?://([^/]+)/")[0],
            "f17kc_partition": raw["partition"],
        }
    )
    unknown = set(df["label_name"]) - set(LABELS)
    if unknown:
        raise ValueError(f"unexpected three_partition_label values: {unknown}")

    # Drop rows we cannot use: unknown skin type, no source URL (can't assign a site),
    # or images from F17k-C's other source website (not used in this project).
    df["drop_reason"] = None
    df.loc[df["site"].notna() & (df["site"] != USED_SITE), "drop_reason"] = "other source website (not used)"
    df.loc[df["site"].isna(), "drop_reason"] = "no source url"
    df.loc[df["fst"] == 0, "drop_reason"] = "unknown fst"
    dropped = df[df["drop_reason"].notna()]
    df = df[df["drop_reason"].isna()].drop(columns=["drop_reason", "site"]).copy()
    df["source"] = "dermaamin"

    df["label"] = df["label_name"].map(LABELS.index)
    df["fst_group"] = df["fst"].map(_FST_TO_GROUP)
    df["fst_group_name"] = df["fst_group"].map(FST_GROUPS.__getitem__)
    df["split"] = df["f17kc_partition"].map({"train": "train", "val": "val", "test": "test_internal"})
    df.attrs["dropped"] = dropped["drop_reason"].value_counts().to_dict()
    return df.reset_index(drop=True)


def split_stats(df: pd.DataFrame) -> pd.DataFrame:
    """Image counts by split x label, per FST group, with totals."""
    t = pd.crosstab([df["split"], df["label_name"]], df["fst_group_name"], margins=True, margins_name="total")
    order = [(s, l) for s in SPLITS for l in LABELS if (s, l) in t.index] + [("total", "")]
    return t.reindex(order)[FST_GROUPS + ["total"]]
