from pathlib import Path
import nibabel as nib
import numpy as np

def is_valid_nifti(p: Path) -> bool:
    """Reject macOS __MACOSX folders, ._ AppleDouble files, and 0-byte empty files."""
    if p.name.startswith(".") or "__MACOSX" in p.parts:
        return False
    try:
        return p.stat().st_size > 0
    except OSError:
        return False

def combine_seg_cq500_volumes(downloads_dir: Path, output_dir: Path):
    """Now we are combinig all the ct scanner that we have in seg_cq500"""
    output_dir.mkdir(parents=True, exist_ok=True)
    
    ct_files = sorted([
        f for f in downloads_dir.rglob("*CT*.nii*")
        if is_valid_nifti(f)
        and "mask" not in f.name.lower()
        and "brain" not in f.name.lower()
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
            brain_nii = nib.load(str(brain_path))
            ich_nii = nib.load(str(ich_path))

            ct_arr = ct_nii.get_fdata(dtype=np.float32)
            brain_arr = brain_nii.get_fdata(dtype=np.float32)
            ich_arr = ich_nii.get_fdata(dtype=np.float32)

            if ct_arr.shape != brain_arr.shape or ct_arr.shape != ich_arr.shape:
                print(f"- Skipping {patient_id}{suffix}: shape mismatch CT={ct_arr.shape}, Brain={brain_arr.shape}, ICH={ich_arr.shape}")
                skipped_count += 1
                continue

            # 1. Combined Labelmap (0 = Background/Skull, 1 = Brain Tissue, 2 = ICH Bleed)
            combined_label_arr = np.zeros(ct_arr.shape, dtype=np.uint8)
            combined_label_arr[brain_arr > 0] = 1
            combined_label_arr[ich_arr > 0] = 2

            # 2. Skull-Stripped Brain CT [0, 80] HU + Highlighted ICH Overlay (250 HU)
            brain_only_ct = np.where(brain_arr > 0, np.clip(ct_arr, 0, 80), -1000.0).astype(np.float32)
            brain_only_ct = np.where(ich_arr > 0, 250.0, brain_only_ct)

            # 3. Save outputs preserving original affine & header
            subject_out_dir = output_dir / f"{patient_id}{suffix}"
            subject_out_dir.mkdir(parents=True, exist_ok=True)

            label_out_path = subject_out_dir / f"{patient_id}{suffix}_combined_labelmap.nii.gz"
            ct_out_path = subject_out_dir / f"{patient_id}{suffix}_combined_brain_ich.nii.gz"

            nib.save(nib.Nifti1Image(combined_label_arr, ct_nii.affine, ct_nii.header), str(label_out_path))
            nib.save(nib.Nifti1Image(brain_only_ct, ct_nii.affine, ct_nii.header), str(ct_out_path))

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
    search_root = seg_cq500_dir if seg_cq500_dir.exists() else downloads_folder
    output_folder = downloads_folder / "Seg-CQ500_Combined"
    
    print(f"Searching in: {search_root}")
    combine_seg_cq500_volumes(search_root, output_folder)