"""
Prepare the dataset.

Dataset: "Food Ingredients and Recipe Dataset with Images" (Kaggle, uploaded by pes12017000148).
  Content: ~13,500 recipes (Title, Ingredients, Instructions, Image_Name) + photos, originally from Epicurious.
  Licence: the Hugging Face mirror of this dataset lists CC BY-SA 3.0. ALWAYS re-check the licence on the
           Kaggle page before you submit/publish, give attribution, and do NOT re-upload the raw data.

Usage:
    python scripts/prepare_dataset.py --download     # needs `pip install kaggle` + API token
    python scripts/prepare_dataset.py                # if you already put the files in data/raw/
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import pandas as pd
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import IMAGES_DIR, KAGGLE_SLUG, PROCESSED_CSV, RAW_DIR, REPORTS_DIR  # noqa: E402
from src.preprocess import REQUIRED_RAW_COLUMNS, clean_dataset, save_processed  # noqa: E402


def download() -> None:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    try:
        subprocess.run(["kaggle", "datasets", "download", "-d", KAGGLE_SLUG, "-p", str(RAW_DIR), "--unzip"],
                       check=True)
    except (FileNotFoundError, subprocess.CalledProcessError):
        raise SystemExit(
            "Automatic download failed. Download manually instead:\n"
            f"  1. Open https://www.kaggle.com/datasets/{KAGGLE_SLUG}\n"
            f"  2. Click Download, unzip it into: {RAW_DIR}\n"
            "  3. Run this script again without --download.")


def find_csv(raw_dir: Path) -> Path:
    for csv in sorted(raw_dir.rglob("*.csv")):
        try:
            cols = set(pd.read_csv(csv, nrows=1).columns)
        except Exception:
            continue
        if REQUIRED_RAW_COLUMNS <= cols:
            return csv
    raise SystemExit(f"No CSV with columns {sorted(REQUIRED_RAW_COLUMNS)} found in {raw_dir}. "
                     "Did you unzip the dataset into data/raw/ ?")


def find_image_dir(raw_dir: Path) -> Path | None:
    best, best_n = None, 0
    for d in [raw_dir, *[p for p in raw_dir.rglob("*") if p.is_dir()]]:
        n = len(list(d.glob("*.jpg")))
        if n > best_n:
            best, best_n = d, n
    return best


def make_thumbnails(df: pd.DataFrame, image_dir: Path | None, max_side: int = 640) -> pd.DataFrame:
    IMAGES_DIR.mkdir(parents=True, exist_ok=True)
    if image_dir is None:
        print("No image folder found - recipes will use placeholder pictures.")
        df["image_name"] = None
        return df
    ok_names, done = [], 0
    for name in df["image_name"]:
        if not isinstance(name, str) or not name.strip():
            ok_names.append(None); continue
        src = image_dir / f"{name}.jpg"
        dst = IMAGES_DIR / f"{name}.jpg"
        if not src.exists():
            ok_names.append(None); continue
        if not dst.exists():
            try:
                with Image.open(src) as im:
                    im = im.convert("RGB"); im.thumbnail((max_side, max_side))
                    im.save(dst, quality=82, optimize=True)
            except Exception:
                ok_names.append(None); continue
        ok_names.append(name); done += 1
        if done % 2000 == 0:
            print(f"  ...{done} images processed")
    df["image_name"] = ok_names
    return df


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--download", action="store_true", help="download from Kaggle first")
    ap.add_argument("--skip-images", action="store_true", help="do not create thumbnails")
    args = ap.parse_args()
    if args.download:
        download()

    csv = find_csv(RAW_DIR)
    print(f"Reading {csv}")
    raw = pd.read_csv(csv)
    df, report = clean_dataset(raw)
    if args.skip_images:
        df["image_name"] = None
    else:
        df = make_thumbnails(df, find_image_dir(RAW_DIR))
    report["rows_with_image"] = int(df["image_name"].notna().sum())

    PROCESSED_CSV.parent.mkdir(parents=True, exist_ok=True)
    save_processed(df, PROCESSED_CSV)
    REPORTS_DIR.mkdir(exist_ok=True)
    (REPORTS_DIR / "cleaning_report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
    print(f"\nSaved {PROCESSED_CSV}. Next: python -m src.evaluate   then   streamlit run app.py")


if __name__ == "__main__":
    main()
