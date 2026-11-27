import argparse
import csv
import re
import shutil
from pathlib import Path
from typing import Dict, List
import nibabel as nib
import numpy as np
from scipy.ndimage import binary_fill_holes, zoom


def is_valid_file(filepath: Path) -> bool:
    """Validate that a file exists, is not a macOS artifact, and is non-empty."""
    if not filepath or not str(filepath) or not filepath.exists() or not filepath.is_file():
        return False
    if filepath.name.startswith("._") or "__MACOSX" in filepath.parts:
        return False
    return filepath.stat().st_size > 0


def find_combined_nifti(p_dir: Path) -> tuple[Path, Path]:
    """
    Locate the paired CT scan (*_combined_brain_ich.nii.gz) and multi-class
    labelmap (*_combined_labelmap.nii.gz) inside a Seg-CQ500 patient folder.
    """
    nifti_files = sorted([
        f for f in p_dir.iterdir()
        if is_valid_file(f) and (f.name.lower().endswith(".nii") or f.name.lower().endswith(".nii.gz"))
    ])

    ct_path = Path("")
    labelmap_path = Path("")

    for f in nifti_files:
        name = f.name.lower()
        if "labelmap" in name or "mask" in name or "seg" in name:
            labelmap_path = f
        elif "brain_ich" in name or "ct" in name:
            ct_path = f

    return ct_path, labelmap_path


def get_base_patient_id(folder_name: str) -> str:
    """Normalize sub-series folders (e.g., 'CQ500-CT-64_45' -> 'CQ500-CT-64') to prevent patient leakage."""
    match = re.match(r"^(CQ500-CT-\d+)", folder_name)
    return match.group(1) if match else folder_name


def check_no_burned_in_labels(ct_arr: np.ndarray, ich_arr: np.ndarray, pid: str) -> None:
    """Stop if the CT still has the ICH mask painted into it (the old 250 HU overlay).

    Real haemorrhage has varying density (about 50-90 HU). If every ICH voxel has the
    same value, or anything above 200 HU, the CT came from the old combining_datasets.py
    and the model input would contain the label. Rerun combining_datasets.py first.
    """
    if not ich_arr.any():
        return
    vals = ct_arr[ich_arr]
    if float(np.std(vals)) < 1e-3 or float(np.median(vals)) >= 200.0:
        raise RuntimeError(
            f"{pid}: ICH voxels in the CT look burned in (median={np.median(vals):.1f} HU, "
            f"std={np.std(vals):.3f}). This file was made by the OLD combining_datasets.py "
            f"(250 HU overlay = label leak). Rerun src/preprocessing/combining_datasets.py, then this script."
        )


def resize_2d_slice(slice_2d: np.ndarray, target_size: int = 224, order: int = 1) -> np.ndarray:
    """Resize a 2D axial CT slice in-plane to (224, 224)."""
    zoom_factors = (target_size / slice_2d.shape[0], target_size / slice_2d.shape[1])
    return zoom(slice_2d, zoom_factors, order=order)


def discover_seg_cq500_subjects(raw_seg_cq500_dir: Path) -> List[Dict]:
    """Discover and validate Seg-CQ500_Combined subjects (multi-class labelmap: 0=bg, 1=brain, 2=ICH)."""
    if not raw_seg_cq500_dir or not raw_seg_cq500_dir.exists():
        return []

    patient_dirs = sorted([
        d for d in raw_seg_cq500_dir.rglob("CQ500-CT-*")
        if d.is_dir() and "__MACOSX" not in d.parts
    ])

    seen_patients = set()
    subjects = []

    for p_dir in patient_dirs:
        base_pid = get_base_patient_id(p_dir.name)
        if base_pid in seen_patients:
            continue

        ct_path, labelmap_path = find_combined_nifti(p_dir)
        if not (is_valid_file(ct_path) and is_valid_file(labelmap_path)) or ct_path == labelmap_path:
            continue

        try:
            ct_nii = nib.load(str(ct_path))
            lbl_nii = nib.load(str(labelmap_path))
            if ct_nii.shape != lbl_nii.shape:
                continue

            dx, dy, dz = ct_nii.header.get_zooms()[:3]
            voxel_vol_ml = float(dx * dy * dz) / 1000.0
            lbl_arr = np.asarray(lbl_nii.dataobj)
            ich_vol_ml = float(np.sum(lbl_arr == 2)) * voxel_vol_ml

            seen_patients.add(base_pid)
            subjects.append({
                "patient_id": base_pid,
                "cohort": "seg_cq500",
                "ct_path": ct_path,
                "labelmap_path": labelmap_path,
                "ich_vol_ml": round(ich_vol_ml, 3),
            })
        except Exception as e:
            print(f"- Skipping Seg-CQ500 {p_dir.name} due to read error: {e}")

    return subjects


def discover_physionet_subjects(physionet_root_dir: Path) -> List[Dict]:
    """
    Discover and validate PhysioNet CT-ICH subjects (ct_scans/<id>.nii + masks/<id>.nii).
    Includes both ICH-positive scans and normal healthy brain scans (ich_vol_ml == 0.0).
    """
    if not physionet_root_dir or not physionet_root_dir.exists():
        return []

    ct_dirs = [d for d in physionet_root_dir.rglob("ct_scans") if d.is_dir() and "__MACOSX" not in d.parts]
    if not ct_dirs:
        return []

    ct_dir = ct_dirs[0]
    mask_dir = ct_dir.parent / "masks"
    if not mask_dir.exists():
        return []

    subjects = []
    ct_files = sorted([
        f for f in ct_dir.iterdir()
        if is_valid_file(f) and (f.name.lower().endswith(".nii") or f.name.lower().endswith(".nii.gz"))
    ])

    for ct_path in ct_files:
        stem = ct_path.name.replace(".nii.gz", "").replace(".nii", "")
        mask_path = mask_dir / f"{stem}.nii"
        if not mask_path.exists():
            mask_path = mask_dir / f"{stem}.nii.gz"
        if not is_valid_file(mask_path):
            continue

        try:
            ct_nii = nib.load(str(ct_path))
            msk_nii = nib.load(str(mask_path))
            if ct_nii.shape != msk_nii.shape:
                continue

            dx, dy, dz = ct_nii.header.get_zooms()[:3]
            voxel_vol_ml = float(dx * dy * dz) / 1000.0
            msk_arr = np.asarray(msk_nii.dataobj)
            ich_vol_ml = float(np.sum(msk_arr > 0)) * voxel_vol_ml

            subjects.append({
                "patient_id": f"PHYSIONET-{stem}",
                "cohort": "physionet_ct_ich",
                "ct_path": ct_path,
                "labelmap_path": mask_path,
                "ich_vol_ml": round(ich_vol_ml, 3),
            })
        except Exception as e:
            print(f"- Skipping PhysioNet {ct_path.name} due to read error: {e}")

    return subjects


def assign_stratified_splits(subjects: List[Dict]) -> None:
    """
    Assign 70% train / 15% val / 15% test splits separately across Normal (0.0 mL)
    and ICH (> 0.0 mL) patients so both classes are guaranteed in every split.
    """
    normal_subjects = sorted([s for s in subjects if s["ich_vol_ml"] == 0.0], key=lambda x: x["patient_id"])
    ich_subjects = sorted([s for s in subjects if s["ich_vol_ml"] > 0.0], key=lambda x: x["ich_vol_ml"])

    for group in (normal_subjects, ich_subjects):
        for index, subject in enumerate(group):
            mod = index % 20
            if mod in (2, 9, 16):
                subject["split"] = "val"
            elif mod in (5, 12, 19):
                subject["split"] = "test"
            else:
                subject["split"] = "train"


def build_clean_dataset(
    raw_seg_cq500_dir: Path,
    processed_dir: Path,
    manifest_csv_path: Path,
    physionet_dir: Path | None = None,
    hu_min: float = 0.0,
    hu_max: float = 80.0,
    target_size: int = 224,
):
    """
    Preprocesses Seg-CQ500_Combined and/or PhysioNet CT-ICH into ONE combined 2.5D
    volume tensor per patient:
      volumes_25d/<patient_id>.npy -> shape (N_valid_slices, 3, 224, 224)

    The CT must be in real HU. The 0-80 HU window is applied HERE (once). The labelmap
    is used only for the brain mask and the has_ich label, never as pixel values.
    """
    volumes_dir = processed_dir / "volumes_25d"
    volumes_dir.mkdir(parents=True, exist_ok=True)

    # STAGE 1: Discover, Validate & Deduplicate Patient Scans Across Cohorts
    cq500_subjects = discover_seg_cq500_subjects(raw_seg_cq500_dir)
    physionet_subjects = discover_physionet_subjects(physionet_dir) if physionet_dir else []
    clean_subjects = cq500_subjects + physionet_subjects

    if not clean_subjects:
        print(f"! No valid subjects found in {raw_seg_cq500_dir} or {physionet_dir}. Check your input paths.")
        return

    n_normal = sum(1 for s in clean_subjects if s["ich_vol_ml"] == 0.0)
    n_ich = sum(1 for s in clean_subjects if s["ich_vol_ml"] > 0.0)
    print(f"[*] Seg-CQ500 subjects        : {len(cq500_subjects)}")
    print(f"[*] PhysioNet CT-ICH subjects : {len(physionet_subjects)}")
    print(f"[*] Total deduplicated scans  : {len(clean_subjects)} (Normal: {n_normal} | ICH: {n_ich})")

    # STAGE 2: Patient-Level Two-Class Volume-Stratified Split (70% Train / 15% Val / 15% Test)
    assign_stratified_splits(clean_subjects)

    # STAGE 3: Brain Windowing, Skull-Stripping & Combined Patient Volume Saving
    manifest_rows = []

    for subject in clean_subjects:
        pid = subject["patient_id"]
        split = subject["split"]
        cohort = subject["cohort"]

        ct_arr = nib.load(str(subject["ct_path"])).get_fdata(dtype=np.float32)
        lbl_arr = np.rint(nib.load(str(subject["labelmap_path"])).get_fdata(dtype=np.float32)).astype(np.int16)

        if cohort == "seg_cq500":
            # Class 1 (normal brain) + Class 2 (ICH) = total brain parenchyma mask
            brain_arr = lbl_arr > 0
            # Class 2 ONLY = ground-truth hemorrhage mask
            ich_arr = lbl_arr == 2
            # Guard against the old 250 HU overlay (label leak)
            check_no_burned_in_labels(ct_arr, ich_arr, pid)
        else:
            # PhysioNet CT-ICH: mask > 0 is hemorrhage; derive soft-tissue brain mask (0 < HU < 100)
            ich_arr = lbl_arr > 0
            soft_tissue = ((ct_arr > 0.0) & (ct_arr < 100.0)) | ich_arr
            brain_arr = np.zeros_like(soft_tissue, dtype=bool)
            for z_idx in range(soft_tissue.shape[2]):
                brain_arr[:, :, z_idx] = binary_fill_holes(soft_tissue[:, :, z_idx])

        ct_windowed = np.clip(ct_arr, hu_min, hu_max)
        ct_norm = (ct_windowed - hu_min) / (hu_max - hu_min)
        ct_clean = np.where(brain_arr, ct_norm, 0.0).astype(np.float32)

        num_slices = ct_clean.shape[2]
        patient_25d_slices = []
        patient_slice_meta = []

        for z in range(num_slices):
            brain_pixels = int(np.sum(brain_arr[:, :, z]))
            if brain_pixels < 500:
                continue

            ich_pixels = int(np.sum(ich_arr[:, :, z]))
            has_ich = 1 if ich_pixels > 0 else 0

            z_prev = max(0, z - 1)
            z_next = min(num_slices - 1, z + 1)

            s_prev = resize_2d_slice(ct_clean[:, :, z_prev], target_size, order=1)
            s_curr = resize_2d_slice(ct_clean[:, :, z], target_size, order=1)
            s_next = resize_2d_slice(ct_clean[:, :, z_next], target_size, order=1)

            tensor_25d = np.stack([s_prev, s_curr, s_next], axis=0).astype(np.float32)
            vol_idx = len(patient_25d_slices)
            patient_25d_slices.append(tensor_25d)

            patient_slice_meta.append({
                "z": z,
                "vol_idx": vol_idx,
                "has_ich": has_ich,
                "ich_pixels": ich_pixels,
                "brain_pixels": brain_pixels,
            })

        if not patient_25d_slices:
            continue

        combined_volume = np.stack(patient_25d_slices, axis=0).astype(np.float32)
        volume_filename = f"{pid}.npy"
        np.save(volumes_dir / volume_filename, combined_volume)

        rel_volume_path = f"volumes_25d/{volume_filename}"

        for meta in patient_slice_meta:
            manifest_rows.append({
                "patient_id": pid,
                "split": split,
                "slice_idx": meta["z"],
                "volume_slice_idx": meta["vol_idx"],
                "tensor_path": rel_volume_path,
                "has_ich": meta["has_ich"],
                "ich_pixels": meta["ich_pixels"],
                "brain_pixels": meta["brain_pixels"],
                "ich_volume_ml": subject["ich_vol_ml"],
            })

    # STAGE 4: Write Master CSV Manifest
    if not manifest_rows:
        print("! No slices extracted.")
        return

    manifest_csv_path.parent.mkdir(parents=True, exist_ok=True)
    with open(manifest_csv_path, mode="w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=manifest_rows[0].keys())
        writer.writeheader()
        writer.writerows(manifest_rows)

    # Also write week3_slice_manifest.csv alias so existing train.py/predict.py defaults work out-of-the-box
    compat_manifest_path = manifest_csv_path.parent / "week3_slice_manifest.csv"
    if compat_manifest_path != manifest_csv_path:
        shutil.copyfile(manifest_csv_path, compat_manifest_path)

    pos_slices = sum(r["has_ich"] for r in manifest_rows)
    neg_slices = len(manifest_rows) - pos_slices
    pos_weight = round(neg_slices / max(pos_slices, 1), 3)

    print("\nWeek 4 Full Cohort Data Preparation Complete!")
    print(f"    Total Deduplicated Patients : {len(set(r['patient_id'] for r in manifest_rows))} (Normal: {n_normal} | ICH: {n_ich})")
    print(f"    Total Clean 2.5D Slices     : {len(manifest_rows)} (Positive ICH: {pos_slices} | Normal Brain: {neg_slices})")
    print(f"    Recommended pos_weight      : {pos_weight}")
    print(f"    Saved CSV Manifest          : {manifest_csv_path}")


if __name__ == "__main__":
    downloads = Path.home() / "Downloads"
    default_cq500 = downloads / "Seg-CQ500_Combined" if (downloads / "Seg-CQ500_Combined").exists() else downloads / "Seg-CQ500"
    default_physionet = downloads / "PhysioNet-CT-ICH"
    default_out = downloads / "Seg-CQ500_Week4_Full"

    parser = argparse.ArgumentParser(description="Preprocess Seg-CQ500 + PhysioNet CT-ICH into 2.5D Volumes")
    parser.add_argument("--cq500-dir", type=Path, default=default_cq500)
    parser.add_argument("--physionet-dir", type=Path, default=default_physionet)
    parser.add_argument("--out-dir", type=Path, default=default_out)
    args = parser.parse_args()

    csv_out = args.out_dir / "week4_slice_manifest.csv"
    print(f"[*] Seg-CQ500 Dir : {args.cq500_dir}")
    print(f"[*] PhysioNet Dir : {args.physionet_dir}")
    print(f"[*] Writing to    : {args.out_dir}\n")

    build_clean_dataset(
        raw_seg_cq500_dir=args.cq500_dir,
        processed_dir=args.out_dir,
        manifest_csv_path=csv_out,
        physionet_dir=args.physionet_dir,
    )