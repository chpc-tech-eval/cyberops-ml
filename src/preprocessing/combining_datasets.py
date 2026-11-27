"""Combine each Seg-CQ500 CT with its brain mask and ICH mask.

For every patient/series this writes two files:

  <pid><suffix>_combined_labelmap.nii.gz   uint8 labelmap: 0 = background/skull, 1 = brain, 2 = ICH
  <pid><suffix>_combined_brain_ich.nii.gz  float32 skull-stripped CT in REAL Hounsfield units

LABEL-LEAK FIX (Nov 2026)
  The previous version painted every ICH voxel as 250 HU in the CT file. preprocessing.py
  then clipped the CT to the 0-80 HU window, so every bleed became a perfectly white (1.0)
  blob in the model input. The model could "detect" haemorrhage by looking for pixels that
  equal exactly 1.0, which is the label itself, not the anatomy. Any metric computed on data
  made by the old script is inflated and must be regenerated.

  Now the CT file keeps the real HU values inside the brain (nothing is clipped here; the
  0-80 window is applied once, later, in preprocessing.py). The ICH location lives ONLY in the
  labelmap, which is used for the has_ich label and never fed to the model.

  Outside the brain the CT is set to BACKGROUND_HU (-1024 HU, air) instead of the old -1000.
  Either value becomes 0 after windowing, so this is only tidier, not a behaviour change.

  The file name keeps "brain_ich" so preprocessing.py still finds it.

Usage
  python src/preprocessing/combining_datasets.py                       # ~/Downloads defaults
  python src/preprocessing/combining_datasets.py --input-dir /data/Seg-CQ500 --output-dir /data/Seg-CQ500_Combined
"""
import argparse
from pathlib import Path

import nibabel as nib
import numpy as np

BACKGROUND_HU = -1024.0  # air; becomes 0 after the 0-80 HU window


def is_valid_nifti(p: Path) -> bool:
    """Reject macOS __MACOSX folders, ._ AppleDouble files, and 0-byte empty files."""
    if p.name.startswith(".") or "__MACOSX" in p.parts:
        return False
    try:
        return p.stat().st_size > 0
    except OSError:
        return False


def make_combined_arrays(ct_arr: np.ndarray, brain_arr: np.ndarray, ich_arr: np.ndarray):
    """Return (labelmap uint8, skull-stripped CT float32 in real HU).

    The CT is NOT modified where ICH is present: the bleed keeps its true density
    (roughly 50-90 HU), exactly as the scanner measured it.
    """
    label = np.zeros(ct_arr.shape, dtype=np.uint8)
    label[brain_arr > 0] = 1
    label[ich_arr > 0] = 2

    # Brain mask = brain OR ich, so a bleed at the brain edge is never cut away.
    inside = (brain_arr > 0) | (ich_arr > 0)
    ct_out = np.where(inside, ct_arr, BACKGROUND_HU).astype(np.float32)
    return label, ct_out


def _float_header(src_header, dtype):
    hdr = src_header.copy()
    hdr.set_data_dtype(dtype)  # avoid int16 re-quantisation with an auto scl_slope
    return hdr


def combine_seg_cq500_volumes(downloads_dir: Path, output_dir: Path):
    """Combine all CT scans found under downloads_dir into output_dir."""
    output_dir.mkdir(parents=True, exist_ok=True)
    output_dir_resolved = output_dir.resolve()

    ct_files = sorted([
        f for f in downloads_dir.rglob("*CT*.nii*")
        if is_valid_nifti(f)
        and "mask" not in f.name.lower()
        and "brain" not in f.name.lower()
        and "combined" not in f.name.lower()           # never re-read our own outputs
        and output_dir_resolved not in f.resolve().parents
    ])

    if not ct_files:
        print(f"! No valid CT NIfTI files found in {downloads_dir}")
        return

    print(f" Found {len(ct_files)} valid CT volume(s). Starting combination...")
    success_count = 0
    skipped_count = 0

    for ct_path in ct_files:
        patient_dir = ct_path.parent
        stem = ct_path.name.replace(".nii.gz", "").replace(".nii", "")

        # Dynamically capture any series suffix (e.g., "" for CT, "_5" for CT_5, "_50" for CT_50)
        suffix = stem[2:] if stem.startswith("CT") else ""

        brain_candidates = [f for f in patient_dir.glob(f"brain{suffix}.nii*") if is_valid_nifti(f)]
        ich_candidates = [f for f in patient_dir.glob(f"ICH_mask{suffix}.nii*") if is_valid_nifti(f)]

        if not brain_candidates or not ich_candidates:
            print(f"- Skipping {patient_dir.name}/{ct_path.name}: missing or empty matching brain{suffix} / ICH_mask{suffix}")
            skipped_count += 1
            continue

        brain_path = brain_candidates[0]
        ich_path = ich_candidates[0]
        patient_id = patient_dir.name if patient_dir != downloads_dir else stem

        try:
            ct_nii = nib.load(str(ct_path))
            ct_arr = ct_nii.get_fdata(dtype=np.float32)
            brain_arr = nib.load(str(brain_path)).get_fdata(dtype=np.float32)
            ich_arr = nib.load(str(ich_path)).get_fdata(dtype=np.float32)

            if ct_arr.shape != brain_arr.shape or ct_arr.shape != ich_arr.shape:
                print(f"- Skipping {patient_id}{suffix}: shape mismatch CT={ct_arr.shape}, Brain={brain_arr.shape}, ICH={ich_arr.shape}")
                skipped_count += 1
                continue

            label_arr, ct_out = make_combined_arrays(ct_arr, brain_arr, ich_arr)

            subject_out_dir = output_dir / f"{patient_id}{suffix}"
            subject_out_dir.mkdir(parents=True, exist_ok=True)
            label_out_path = subject_out_dir / f"{patient_id}{suffix}_combined_labelmap.nii.gz"
            ct_out_path = subject_out_dir / f"{patient_id}{suffix}_combined_brain_ich.nii.gz"

            nib.save(nib.Nifti1Image(label_arr, ct_nii.affine, _float_header(ct_nii.header, np.uint8)), str(label_out_path))
            nib.save(nib.Nifti1Image(ct_out, ct_nii.affine, _float_header(ct_nii.header, np.float32)), str(ct_out_path))

            print(f"- Combined: {patient_id}{suffix}")
            success_count += 1

        except Exception as e:
            print(f"[!] Error processing {patient_id}/{ct_path.name}: {e}")
            skipped_count += 1

    print(f"\n Finished! Successfully combined: {success_count} | Skipped: {skipped_count}")
    print(f"    Output directory: {output_dir}")


if __name__ == "__main__":
    downloads_folder = Path.home() / "Downloads"
    seg_cq500_dir = downloads_folder / "Seg-CQ500"
    default_in = seg_cq500_dir if seg_cq500_dir.exists() else downloads_folder

    parser = argparse.ArgumentParser(description="Combine Seg-CQ500 CT + brain + ICH masks (real HU, no label burn-in)")
    parser.add_argument("--input-dir", type=Path, default=default_in)
    parser.add_argument("--output-dir", type=Path, default=downloads_folder / "Seg-CQ500_Combined")
    args = parser.parse_args()

    print(f"Searching in: {args.input_dir}")
    combine_seg_cq500_volumes(args.input_dir, args.output_dir)
