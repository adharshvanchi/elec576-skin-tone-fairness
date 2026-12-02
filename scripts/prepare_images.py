"""Unpack the F17k-C renamed image archive and check every split image.

The archive is Fitzpatrick17k_CategorizedAbbrvs.zip from Zenodo record 11101338
(all 16,577 Fitzpatrick17k images, renamed by the F17k-C authors). It is
downloaded by hand in a browser (see adharsh-tasks.md).

Images are located by file name, so the script works whatever folder nesting
the archive uses; each split CSV's `relpath` is rewritten to the found path
relative to data/f17k/. Writes results/image_check.json.

Usage:
    python scripts/prepare_images.py --zip /mnt/c/Users/adhar/Downloads/Fitzpatrick17k_CategorizedAbbrvs.zip
    python scripts/prepare_images.py            # images already extracted in data/f17k/
"""

from __future__ import annotations

import argparse
import json
import sys
import zipfile
from pathlib import Path

import pandas as pd
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[1]
IMG_ROOT = REPO_ROOT / "data" / "f17k"
EXTS = {".jpg", ".jpeg", ".png"}


def safe_extract(zip_path: Path, dest: Path) -> None:
    dest.mkdir(parents=True, exist_ok=True)
    root = dest.resolve()
    with zipfile.ZipFile(zip_path) as zf:
        for member in zf.infolist():
            target = (dest / member.filename).resolve()
            if not target.is_relative_to(root):  # refuse path traversal
                raise ValueError(f"unsafe path in archive: {member.filename}")
        zf.extractall(dest)
        # The archive wraps everything in one folder (Categorized_AbbrvName/); move its
        # contents up so paths match the split CSVs' relpath column.
        tops = {Path(n).parts[0] for n in zf.namelist()}
    if len(tops) == 1 and (dest / (top := tops.pop())).is_dir():
        for child in (dest / top).iterdir():
            child.rename(dest / child.name)
        (dest / top).rmdir()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--zip", type=Path, help="path to Fitzpatrick17k_CategorizedAbbrvs.zip")
    args = ap.parse_args()

    if args.zip:
        print(f"Extracting {args.zip} -> {IMG_ROOT}")
        safe_extract(args.zip, IMG_ROOT)

    index: dict[str, list[Path]] = {}
    for p in IMG_ROOT.rglob("*"):
        if p.suffix.lower() in EXTS:
            index.setdefault(p.name, []).append(p)
    print(f"Found {sum(map(len, index.values()))} image files under {IMG_ROOT}")

    report = {"images_found": sum(map(len, index.values())), "splits": {}}
    ok_all = True
    for csv in sorted((REPO_ROOT / "splits").glob("f17kc_*.csv")):
        df = pd.read_csv(csv)
        missing, ambiguous, unreadable, paths = [], [], [], []
        for relpath in df["relpath"]:
            hits = index.get(Path(relpath).name, [])
            if not hits:
                missing.append(relpath)
                paths.append(relpath)
                continue
            if len(hits) > 1:
                ambiguous.append(relpath)
            path = hits[0]
            try:
                with Image.open(path) as im:
                    im.convert("RGB").load()
            except Exception:
                unreadable.append(relpath)
            paths.append(str(path.relative_to(IMG_ROOT)))
        df["relpath"] = paths
        df.to_csv(csv, index=False)
        ok = not (missing or unreadable)
        ok_all &= ok
        report["splits"][csv.stem] = {
            "rows": len(df), "missing": len(missing), "unreadable": len(unreadable),
            "ambiguous_names": len(ambiguous), "examples_missing": missing[:10], "examples_unreadable": unreadable[:10],
        }
        print(f"{csv.stem:<22} rows {len(df):>5}  missing {len(missing):>4}  unreadable {len(unreadable):>3}  ambiguous {len(ambiguous):>3}")

    out = REPO_ROOT / "results" / "image_check.json"
    out.write_text(json.dumps(report, indent=2))
    print(f"Wrote {out}")
    return 0 if ok_all else 1


if __name__ == "__main__":
    sys.exit(main())
