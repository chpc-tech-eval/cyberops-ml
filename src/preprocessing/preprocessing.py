import csv
import re
from pathlib import Path
import nibabel as nib
import numpy as np
from scipy.ndimage import zoom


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
    labelmap (*_combined_labelmap.nii.gz) inside a patient folder.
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


def resize_2d_slice(slice_2d: np.ndarray, target_size: int = 224, order: int = 1) -> np.ndarray:
    """Resize a 2D axial CT slice in-plane to (224, 224)."""
    zoom_factors = (target_size / slice_2d.shape[0], target_size / slice_2d.shape[1])
    return zoom(slice_2d, zoom_factors, order=order)


def build_clean_dataset(
    raw_seg_cq500_dir: Path,
    processed_dir: Path,
    manifest_csv_path: Path,
    hu_min: float = 0.0,
    hu_max: float = 80.0,
    target_size: int = 224,
):
    """
    Preprocesses Seg-CQ500_Combined into ONE combined 2.5D volume tensor per patient:
      volumes_25d/<patient_id>.npy -> shape (N_valid_slices, 3, 224, 224)

    Labelmap classes:
      0 = Background (skull/air)
      1 = Normal brain parenchyma
      2 = Intracranial hemorrhage (ICH)
    """
    volumes_dir = processed_dir / "volumes_25d"
    volumes_dir.mkdir(parents=True, exist_ok=True)

    # STAGE 1: Discover, Validate & Deduplicate Patient Scans
    patient_dirs = sorted([
        d for d in raw_seg_cq500_dir.rglob("CQ500-CT-*")
        if d.is_dir() and "__MACOSX" not in d.parts
    ])

    seen_patients = set()
    clean_subjects = []

    for p_dir in patient_dirs:
        base_pid = get_base_patient_id(p_dir.name)
        if base_pid in seen_patients:
            continue

        ct_path, labelmap_path = find_combined_nifti(p_dir)

        if not (is_valid_file(ct_path) and is_valid_file(labelmap_path)):
            found_names = [f.name for f in p_dir.iterdir()]
            print(f"- Skipping {p_dir.name}: missing or 0-byte NIfTI files (found: {found_names})")
            continue

        if ct_path == labelmap_path:
            print(f"- Skipping {p_dir.name}: duplicate file path matched ({ct_path.name})")
            continue

        try:
            ct_nii = nib.load(str(ct_path))
            lbl_nii = nib.load(str(labelmap_path))

            if ct_nii.shape != lbl_nii.shape:
                print(f"- Skipping {p_dir.name}: shape mismatch {ct_nii.shape} vs {lbl_nii.shape}")
                continue

            dx, dy, dz = ct_nii.header.get_zooms()[:3]
            voxel_vol_ml = float(dx * dy * dz) / 1000.0

            lbl_arr = np.asarray(lbl_nii.dataobj)
            # Class 2 specifically marks hemorrhage voxels
            ich_vol_ml = float(np.sum(lbl_arr == 2)) * voxel_vol_ml

            seen_patients.add(base_pid)
            clean_subjects.append({
                "patient_id": base_pid,
                "ct_path": ct_path,
                "labelmap_path": labelmap_path,
                "ich_vol_ml": round(ich_vol_ml, 3),
            })
        except Exception as e:
            print(f"- Skipping {p_dir.name} due to read error: {e}")

    if not clean_subjects:
        print(f"! No valid subjects found in {raw_seg_cq500_dir}. Check your input path.")
        return

    print(f"[*] Valid deduplicated subjects ready for processing: {len(clean_subjects)}")

    # STAGE 2: Patient-Level Volume-Stratified Split (70% Train / 15% Val / 15% Test)
    clean_subjects.sort(key=lambda X: X["ich_vol_ml"])
    for index, subject in enumerate(clean_subjects):
        mod = index % 20
        if mod in (2, 9, 16):
            subject["split"] = "val"
        elif mod in (5, 12, 19):
            subject["split"] = "test"
        else:
            subject["split"] = "train"

    # STAGE 3: Brain Windowing, Skull-Stripping & Combined Patient Volume Saving
    manifest_rows = []

    for subject in clean_subjects:
        pid = subject["patient_id"]
        split = subject["split"]

        ct_arr = nib.load(str(subject["ct_path"])).get_fdata(dtype=np.float32)
        lbl_arr = np.rint(nib.load(str(subject["labelmap_path"])).get_fdata(dtype=np.float32)).astype(np.int16)

        # Class 1 (normal brain) + Class 2 (ICH) = total brain parenchyma mask
        brain_arr = lbl_arr > 0
        # Class 2 ONLY = ground-truth hemorrhage mask
        ich_arr = lbl_arr == 2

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
        print(f"! No slices extracted from {raw_seg_cq500_dir}.")
        return

    manifest_csv_path.parent.mkdir(parents=True, exist_ok=True)
    with open(manifest_csv_path, mode="w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=manifest_rows[0].keys())
        writer.writeheader()
        writer.writerows(manifest_rows)

    pos_slices = sum(r["has_ich"] for r in manifest_rows)
    neg_slices = len(manifest_rows) - pos_slices
    pos_weight = round(neg_slices / max(pos_slices, 1), 3)

    print("\nWeek 3 Data Preparation Complete!")
    print(f"    Total Deduplicated Patients : {len(set(r['patient_id'] for r in manifest_rows))}")
    print(f"    Total Clean 2.5D Slices     : {len(manifest_rows)} (Positive ICH: {pos_slices} | Normal Brain: {neg_slices})")
    print(f"    Recommended pos_weight      : {pos_weight}")
    print(f"    Saved CSV Manifest          : {manifest_csv_path}")


if __name__ == "__main__":
    downloads = Path.home() / "Downloads"
    raw_dir = downloads / "Seg-CQ500_Combined" if (downloads / "Seg-CQ500_Combined").exists() else downloads / "Seg-CQ500"
    out_dir = downloads / "Seg-CQ500_Week3_Ready"
    csv_out = out_dir / "week3_slice_manifest.csv"

    print(f"[*] Reading from : {raw_dir}")
    print(f"[*] Writing to   : {out_dir}\n")

    build_clean_dataset(raw_dir, out_dir, csv_out)