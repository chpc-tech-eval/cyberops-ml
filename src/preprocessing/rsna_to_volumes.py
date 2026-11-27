"""Convert RSNA 2019 Intracranial Hemorrhage DICOMs into the team's 2.5D volume format.

Output (identical to src/preprocessing/preprocessing.py, so data/dataset.py, train.py and
predict.py work unchanged):

  <out>/volumes_25d/<patient_id>.npy   float32, shape (N_kept_slices, 3, 224, 224)
                                       channels = slices z-1, z, z+1, 0-80 HU window -> 0..1,
                                       outside the brain mask = 0
  <out>/rsna_slice_manifest.csv        one row per kept slice, same columns as the Seg-CQ500
                                       manifest: patient_id, split, slice_idx, volume_slice_idx,
                                       tensor_path, has_ich, ich_pixels, brain_pixels, ich_volume_ml
  <out>/week3_slice_manifest.csv       copy of the above (the name train.py/predict.py look for)
  <out>/rsna_series_metadata.csv       one row per converted series (UIDs, spacing, counts) for provenance
  <out>/rsna_conversion_summary.json   counts per split, settings, seed
  <cache>/rsna_headers.csv             DICOM header cache (built once, reused on reruns)

Differences from the Seg-CQ500 manifest (documented in data/README_RSNA.md):
  * has_ich  = the 'any' column of stage_2_train.csv (slice-level label by radiologists).
  * ich_pixels = -1 and ich_volume_ml = -1: RSNA has no segmentation masks, so these are
    "not available". dataset.py never reads them. Filter them out (== -1) before any analysis.
  * brain_pixels comes from a simple HU-threshold brain mask (see simple_brain_mask), not from
    a manual segmentation.
  * One series per patient is converted, so volumes_25d/<patient_id>.npy stays one file per
    patient and the split is at patient level.

Steps
  1. Read stage_2_train.csv, keep the 'any' label per image (duplicates dropped).
  2. Read the DICOM headers (no pixels) of every image, or load them from the cache.
  3. Group images into series by (StudyInstanceUID, SeriesInstanceUID) and sort each series
     by ImagePositionPatient z.
  4. Pick one series per patient. Sample N positive patients (any slice positive) and N
     negative patients with a fixed seed.
  5. Split patients 70/15/15 (stratified by positive/negative) so no patient is in two splits.
  6. For each series: pixels -> HU (RescaleSlope/Intercept + the RSNA 12-bit fix),
     brain mask, 0-80 HU window, resize to 224, stack z-1/z/z+1, save .npy.

Kaggle example (Notebook with the competition data attached):
  python rsna_to_volumes.py \
      --rsna-dir /kaggle/input/rsna-intracranial-hemorrhage-detection/rsna-intracranial-hemorrhage-detection \
      --out-dir /kaggle/working/RSNA_25D --n-pos-patients 150 --n-neg-patients 150

Quick smoke test (only scans 20k headers, so series are incomplete):
  python rsna_to_volumes.py --rsna-dir ... --out-dir /kaggle/working/RSNA_test \
      --scan-limit 20000 --keep-gapped --n-pos-patients 10 --n-neg-patients 10

Size guide: one kept slice = 3*224*224*4 bytes = 0.6 MB. A series keeps ~25-35 slices, so
300 patients is about 9,000 slices / 5.5 GB. Kaggle /kaggle/working is limited to ~20 GB.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.ndimage import binary_fill_holes, binary_opening, label as cc_label, zoom

HU_MIN, HU_MAX = 0.0, 80.0
TARGET_SIZE = 224
MIN_BRAIN_PIXELS = 500          # same rule as preprocessing.py (measured at native resolution)
NOT_AVAILABLE = -1              # value written for ich_pixels / ich_volume_ml

MANIFEST_COLUMNS = [
    "patient_id", "split", "slice_idx", "volume_slice_idx", "tensor_path",
    "has_ich", "ich_pixels", "brain_pixels", "ich_volume_ml",
]
HEADER_TAGS = [
    "PatientID", "StudyInstanceUID", "SeriesInstanceUID", "ImagePositionPatient",
    "RescaleSlope", "RescaleIntercept", "BitsStored", "PixelRepresentation",
    "Rows", "Columns", "PixelSpacing", "SliceThickness",
]


# ----------------------------------------------------------------------------- labels
def load_any_labels(csv_path: Path) -> pd.DataFrame:
    """stage_2_train.csv rows look like 'ID_12cadc6af_any,1'. Keep only the 'any' rows."""
    df = pd.read_csv(csv_path)
    df = df.drop_duplicates(subset="ID")
    df = df[df["ID"].str.endswith("_any")]
    out = pd.DataFrame({
        "image_id": df["ID"].str.slice(0, -len("_any")),
        "has_ich": df["Label"].astype(int),
    })
    print(f"[labels] {len(out):,} images, {out['has_ich'].sum():,} positive ({out['has_ich'].mean():.1%})")
    return out.reset_index(drop=True)


# ----------------------------------------------------------------------------- headers
def _first(v):
    try:
        import pydicom
        if isinstance(v, pydicom.multival.MultiValue):
            return v[0]
    except ImportError:
        pass
    return v


def read_one_header(path: Path) -> dict:
    import pydicom
    ds = pydicom.dcmread(str(path), stop_before_pixels=True, specific_tags=HEADER_TAGS)
    ipp = getattr(ds, "ImagePositionPatient", None)
    ps = getattr(ds, "PixelSpacing", None)
    st = getattr(ds, "SliceThickness", None)
    return {
        "image_id": path.stem,
        "PatientID": str(ds.PatientID),
        "StudyInstanceUID": str(ds.StudyInstanceUID),
        "SeriesInstanceUID": str(ds.SeriesInstanceUID),
        "z": float(ipp[2]) if ipp is not None else np.nan,
        "pixel_spacing_mm": float(ps[0]) if ps is not None else np.nan,
        "slice_thickness_mm": float(st) if st not in (None, "") else np.nan,
        "rows": int(getattr(ds, "Rows", 0)),
        "cols": int(getattr(ds, "Columns", 0)),
    }


def scan_headers(dicom_dir: Path, image_ids: list[str], workers: int, limit: int | None) -> pd.DataFrame:
    if limit:
        image_ids = image_ids[:limit]
    paths = [dicom_dir / f"{i}.dcm" for i in image_ids]

    def safe(p):
        try:
            return read_one_header(p)
        except Exception as exc:  # missing / corrupt file
            return {"image_id": p.stem, "error": f"{type(exc).__name__}: {exc}"}

    t0 = time.perf_counter()
    rows = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for i, r in enumerate(pool.map(safe, paths, chunksize=256), 1):
            rows.append(r)
            if i % 50000 == 0:
                rate = i / (time.perf_counter() - t0)
                print(f"[headers] {i:,}/{len(paths):,} ({rate:,.0f}/s, ~{(len(paths) - i) / rate / 60:.1f} min left)")
    df = pd.DataFrame(rows)
    n_err = int(df["error"].notna().sum()) if "error" in df else 0
    print(f"[headers] read {len(df):,} in {time.perf_counter() - t0:.0f}s, {n_err} unreadable")
    return df


# ----------------------------------------------------------------------------- series
def build_series_table(headers: pd.DataFrame, labels: pd.DataFrame) -> pd.DataFrame:
    """Group images into series and sort each series by z (ImagePositionPatient[2])."""
    h = headers.copy()
    if "error" in h:
        h = h[h["error"].isna()].drop(columns=["error"])
    h = h.dropna(subset=["z"]).merge(labels, on="image_id", how="inner")
    h = h.sort_values(["StudyInstanceUID", "SeriesInstanceUID", "z"]).reset_index(drop=True)
    h["series_key"] = h["StudyInstanceUID"] + "|" + h["SeriesInstanceUID"]
    return h


def series_has_gaps(z: np.ndarray, factor: float = 1.5) -> bool:
    """True if the z spacing has a hole (missing slices) or duplicate positions."""
    if len(z) < 3:
        return True
    dz = np.diff(np.sort(z))
    med = float(np.median(dz))
    if med <= 0:
        return True
    return bool((dz > factor * med).any() or (dz < 1e-3).any())


def choose_series(images: pd.DataFrame, n_pos: int, n_neg: int, seed: int,
                  min_slices: int, keep_gapped: bool) -> pd.DataFrame:
    """One series per patient, then sample positive / negative patients."""
    per_series = images.groupby("series_key").agg(
        PatientID=("PatientID", "first"),
        StudyInstanceUID=("StudyInstanceUID", "first"),
        SeriesInstanceUID=("SeriesInstanceUID", "first"),
        n_images=("image_id", "size"),
        n_pos_images=("has_ich", "sum"),
        z_list=("z", lambda s: s.to_numpy()),
    ).reset_index()
    per_series["has_gaps"] = per_series["z_list"].apply(series_has_gaps)
    ok = per_series[per_series["n_images"] >= min_slices]
    if not keep_gapped:
        ok = ok[~ok["has_gaps"]]
    print(f"[series] {len(per_series):,} series, {len(ok):,} usable "
          f"(>= {min_slices} slices{'' if keep_gapped else ', no z gaps'})")

    # one series per patient: the one with the most images (ties -> first by UID)
    ok = ok.sort_values(["PatientID", "n_images", "series_key"], ascending=[True, False, True])
    ok = ok.drop_duplicates(subset="PatientID", keep="first")
    ok = ok.assign(patient_positive=(ok["n_pos_images"] > 0).astype(int))

    pos = ok[ok["patient_positive"] == 1]
    neg = ok[ok["patient_positive"] == 0]
    n_pos, n_neg = min(n_pos, len(pos)), min(n_neg, len(neg))
    chosen = pd.concat([pos.sample(n_pos, random_state=seed), neg.sample(n_neg, random_state=seed)])
    print(f"[series] chose {n_pos} positive + {n_neg} negative patients (seed {seed})")
    return chosen.drop(columns=["z_list"]).reset_index(drop=True)


def assign_patient_splits(chosen: pd.DataFrame, seed: int, val: float = 0.15, test: float = 0.15) -> pd.DataFrame:
    """Patient-level 70/15/15 split, stratified by positive/negative patient."""
    rng = np.random.default_rng(seed)
    chosen = chosen.copy()
    chosen["split"] = "train"
    for _, grp in chosen.groupby("patient_positive"):
        idx = grp.index.to_numpy().copy()
        rng.shuffle(idx)
        n = len(idx)
        n_val = max(1, int(round(n * val))) if n >= 3 else 0
        n_test = max(1, int(round(n * test))) if n >= 3 else 0
        chosen.loc[idx[:n_val], "split"] = "val"
        chosen.loc[idx[n_val:n_val + n_test], "split"] = "test"
    return chosen


# ----------------------------------------------------------------------------- pixels
def needs_intercept_fix(bits_stored, pixel_representation, intercept) -> bool:
    """Known RSNA 2019 quirk: some 12-bit unsigned images have a wrong intercept."""
    return int(bits_stored) == 12 and int(pixel_representation) == 0 and float(intercept) > -100


def dicom_to_hu(ds) -> np.ndarray:
    img = ds.pixel_array.astype(np.float32)
    slope = float(_first(getattr(ds, "RescaleSlope", 1)))
    intercept = float(_first(getattr(ds, "RescaleIntercept", 0)))
    if needs_intercept_fix(getattr(ds, "BitsStored", 16), getattr(ds, "PixelRepresentation", 1), intercept):
        img = img + 1000
        img[img >= 4096] -= 4096
        intercept = -1000.0
    return img * slope + intercept


def simple_brain_mask(hu: np.ndarray) -> np.ndarray:
    """Rough intracranial mask from HU alone (no labels are used, so no leak).

    soft tissue (-15..100 HU, covers brain, CSF and fresh blood up to ~100 HU)
      -> opening (cuts thin bridges to the scalp)
      -> largest connected component (the brain, separated from the scalp by the skull)
      -> fill holes (ventricles, dense bleeds)
    Lower slices through the face/neck can pick soft tissue instead of brain; those have
    few brain pixels after cropping and most are dropped by MIN_BRAIN_PIXELS.
    """
    soft = (hu > -15.0) & (hu < 100.0)
    soft = binary_opening(soft, iterations=2)
    lab, n = cc_label(soft)
    if n == 0:
        return np.zeros_like(soft, dtype=bool)
    sizes = np.bincount(lab.ravel())
    sizes[0] = 0
    mask = lab == int(sizes.argmax())
    return binary_fill_holes(mask)


def resize_2d_slice(slice_2d: np.ndarray, target_size: int = TARGET_SIZE, order: int = 1) -> np.ndarray:
    """Same resize as preprocessing.py (scipy zoom, bilinear)."""
    zf = (target_size / slice_2d.shape[0], target_size / slice_2d.shape[1])
    return zoom(slice_2d, zf, order=order)


def series_to_volume(hu_stack: np.ndarray, labels: np.ndarray):
    """hu_stack (Z, H, W) sorted by z -> (tensor (N,3,224,224) float32, list of slice metadata)."""
    num = hu_stack.shape[0]
    masks = np.stack([simple_brain_mask(hu_stack[z]) for z in range(num)])
    norm = (np.clip(hu_stack, HU_MIN, HU_MAX) - HU_MIN) / (HU_MAX - HU_MIN)
    clean = np.where(masks, norm, 0.0).astype(np.float32)
    resized = [resize_2d_slice(clean[z]) for z in range(num)]

    tensors, meta = [], []
    for z in range(num):
        brain_pixels = int(masks[z].sum())
        if brain_pixels < MIN_BRAIN_PIXELS:
            continue
        zp, zn = max(0, z - 1), min(num - 1, z + 1)
        tensors.append(np.stack([resized[zp], resized[z], resized[zn]], axis=0).astype(np.float32))
        meta.append({"z": z, "vol_idx": len(tensors) - 1, "has_ich": int(labels[z]), "brain_pixels": brain_pixels})
    if not tensors:
        return None, []
    return np.stack(tensors, axis=0).astype(np.float32), meta


def load_series_hu(paths: list[Path]) -> np.ndarray:
    import pydicom
    slices = [dicom_to_hu(pydicom.dcmread(str(p))) for p in paths]
    shapes = {s.shape for s in slices}
    if len(shapes) != 1:
        raise ValueError(f"mixed slice shapes in series: {shapes}")
    return np.stack(slices, axis=0)


# ----------------------------------------------------------------------------- main
def convert(rsna_dir: Path, out_dir: Path, n_pos: int, n_neg: int, seed: int = 42,
            header_cache: Path | None = None, scan_limit: int | None = None, workers: int = 16,
            min_slices: int = 10, keep_gapped: bool = False, train_dir_name: str = "stage_2_train",
            labels_csv_name: str = "stage_2_train.csv") -> dict:
    t_start = time.perf_counter()
    dicom_dir = rsna_dir / train_dir_name
    volumes_dir = out_dir / "volumes_25d"
    volumes_dir.mkdir(parents=True, exist_ok=True)
    header_cache = header_cache or (out_dir / "rsna_headers.csv")

    labels = load_any_labels(rsna_dir / labels_csv_name)

    if header_cache.exists():
        headers = pd.read_csv(header_cache)
        print(f"[headers] loaded {len(headers):,} rows from cache {header_cache}")
    else:
        headers = scan_headers(dicom_dir, labels["image_id"].tolist(), workers, scan_limit)
        header_cache.parent.mkdir(parents=True, exist_ok=True)
        headers.to_csv(header_cache, index=False)
        print(f"[headers] cached to {header_cache} (reuse it with --header-cache to skip this step)")

    images = build_series_table(headers, labels)
    chosen = choose_series(images, n_pos, n_neg, seed, min_slices, keep_gapped)
    chosen = assign_patient_splits(chosen, seed)
    if chosen.empty:
        raise SystemExit("No usable series found. With --scan-limit, also pass --keep-gapped.")

    manifest_rows, series_rows, failed = [], [], []
    for i, s in enumerate(chosen.itertuples(index=False), 1):
        imgs = images[images["series_key"] == s.series_key].sort_values("z")
        pid = s.PatientID
        try:
            hu = load_series_hu([dicom_dir / f"{iid}.dcm" for iid in imgs["image_id"]])
            vol, meta = series_to_volume(hu, imgs["has_ich"].to_numpy())
        except Exception as exc:
            failed.append({"patient_id": pid, "series_key": s.series_key, "error": f"{type(exc).__name__}: {exc}"})
            continue
        if vol is None:
            failed.append({"patient_id": pid, "series_key": s.series_key, "error": "no slice with enough brain"})
            continue

        np.save(volumes_dir / f"{pid}.npy", vol)
        rel = f"volumes_25d/{pid}.npy"
        image_ids = imgs["image_id"].tolist()
        for m in meta:
            manifest_rows.append({
                "patient_id": pid, "split": s.split, "slice_idx": m["z"], "volume_slice_idx": m["vol_idx"],
                "tensor_path": rel, "has_ich": m["has_ich"], "ich_pixels": NOT_AVAILABLE,
                "brain_pixels": m["brain_pixels"], "ich_volume_ml": NOT_AVAILABLE,
            })
        series_rows.append({
            "patient_id": pid, "split": s.split, "StudyInstanceUID": s.StudyInstanceUID,
            "SeriesInstanceUID": s.SeriesInstanceUID, "n_images": int(s.n_images), "n_kept_slices": len(meta),
            "n_pos_kept_slices": int(sum(m["has_ich"] for m in meta)), "has_gaps": bool(s.has_gaps),
            "pixel_spacing_mm": float(imgs["pixel_spacing_mm"].iloc[0]),
            "slice_thickness_mm": float(imgs["slice_thickness_mm"].iloc[0]),
            "first_image_id": image_ids[0], "last_image_id": image_ids[-1],
        })
        if i % 25 == 0 or i == len(chosen):
            print(f"[convert] {i}/{len(chosen)} series, {len(manifest_rows):,} slices so far")

    if not manifest_rows:
        raise SystemExit("No slices were written. See failed series above.")

    manifest_path = out_dir / "rsna_slice_manifest.csv"
    with open(manifest_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=MANIFEST_COLUMNS)
        w.writeheader()
        w.writerows(manifest_rows)
    shutil.copyfile(manifest_path, out_dir / "week3_slice_manifest.csv")
    pd.DataFrame(series_rows).to_csv(out_dir / "rsna_series_metadata.csv", index=False)
    if failed:
        pd.DataFrame(failed).to_csv(out_dir / "rsna_failed_series.csv", index=False)

    man = pd.DataFrame(manifest_rows)
    pos = int(man["has_ich"].sum())
    summary = {
        "source": "RSNA Intracranial Hemorrhage Detection 2019, stage_2_train",
        "seed": seed, "hu_window": [HU_MIN, HU_MAX], "target_size": TARGET_SIZE,
        "min_brain_pixels": MIN_BRAIN_PIXELS, "keep_gapped": keep_gapped, "scan_limit": scan_limit,
        "patients": int(man["patient_id"].nunique()), "slices": int(len(man)),
        "positive_slices": pos, "negative_slices": int(len(man) - pos),
        "recommended_pos_weight": round((len(man) - pos) / max(pos, 1), 3),
        "failed_series": len(failed),
        "per_split": {
            sp: {"patients": int(g["patient_id"].nunique()), "slices": int(len(g)),
                 "positive_rate": round(float(g["has_ich"].mean()), 4)}
            for sp, g in man.groupby("split")
        },
        "not_available_columns": {"ich_pixels": NOT_AVAILABLE, "ich_volume_ml": NOT_AVAILABLE},
        "disk_gb": round(sum(p.stat().st_size for p in volumes_dir.glob("*.npy")) / 1e9, 2),
        "minutes": round((time.perf_counter() - t_start) / 60, 1),
    }
    with open(out_dir / "rsna_conversion_summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2))
    return summary


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rsna-dir", type=Path, required=True,
                    help="folder containing stage_2_train.csv and stage_2_train/")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--n-pos-patients", type=int, default=150, help="patients with at least one ICH slice")
    ap.add_argument("--n-neg-patients", type=int, default=150, help="patients with no ICH slice")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--header-cache", type=Path, default=None,
                    help="CSV of DICOM headers; created if missing (default <out-dir>/rsna_headers.csv)")
    ap.add_argument("--scan-limit", type=int, default=None, help="only read this many headers (smoke tests)")
    ap.add_argument("--keep-gapped", action="store_true", help="keep series with missing slices")
    ap.add_argument("--min-slices", type=int, default=10)
    ap.add_argument("--workers", type=int, default=min(32, (os.cpu_count() or 4) * 4))
    args = ap.parse_args()
    convert(args.rsna_dir, args.out_dir, args.n_pos_patients, args.n_neg_patients, args.seed,
            args.header_cache, args.scan_limit, args.workers, args.min_slices, args.keep_gapped)


if __name__ == "__main__":
    main()
