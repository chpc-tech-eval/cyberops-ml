import os
import nibabel as nib
import numpy as np


def load_nifti_scan(file_path):
  """Opens a NIfTI medical scan (.nii or .nii.gz) from ISLES'24 or CQ500

  and returns it as a 3D numpy array.
  """
  if not os.path.exists(file_path):
    print(f"[ERROR] File not found at: {file_path}")
    return None

  # Load the NIfTI file using nibabel
  img = nib.load(file_path)
  scan_array = img.get_fdata()
  print(f"[SUCCESS] Loaded scan shape: {scan_array.shape}")
  return scan_array


def window_hu_intensity(scan_array, window_center=40, window_width=400):
  """Applies Hounsfield Unit (HU) windowing to isolate blood vessels and soft tissue.

  - Center=40, Width=400 is the standard clinical window for vascular/soft
  tissue structures.
  - This clips out unwanted background elements like bone and air, leaving
    cleaner data for your future machine learning model.
  """
  if scan_array is None:
    return None

  img_min = window_center - window_width // 2
  img_max = window_center + window_width // 2

  # Clip pixel values outside the window range
  windowed_img = np.clip(scan_array, img_min, img_max)

  # Normalize the pixel values to a clean range between 0.0 and 1.0 for neural networks
  normalized_img = (windowed_img - img_min) / (img_max - img_min)
  return normalized_img


if __name__ == "__main__":
  print("--- CHPC Team CyberOps: Preprocessing Pipeline Test ---")

  # Path to a small test sample file you can put in your local 'data/' folder
  sample_path = "data/sample_scan.nii.gz"

  print(f"Looking for sample file at: {sample_path}")
  raw_scan = load_nifti_scan(sample_path)

  if raw_scan is not None:
    processed_scan = window_hu_intensity(raw_scan)
    print(
        "[COMPLETED] Preprocessed scan shape ready for model input:"
        f" {processed_scan.shape}"
    )
  else:
    print(
        "[INFO] No sample file detected yet. Once you place a sample .nii.gz file"
        " in 'data/', run this script again!"
    )