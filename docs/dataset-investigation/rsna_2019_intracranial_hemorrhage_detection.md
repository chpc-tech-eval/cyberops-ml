# RSNA 2019 Intracranial Hemorrhage Detection

## Source

- Kaggle competition "RSNA Intracranial Hemorrhage Detection" (2019), `stage_2_train` images (DICOM, approximately 459 GB in total).
- Labels are taken from `stage_2_train.csv`, which provides one row per slice and haemorrhage subtype. Only the `any` label is used, giving a binary task: haemorrhage present or absent.

## Sampling

The full dataset exceeded the storage and time available. The first plan was to sample 10,000 positive and 10,000 negative slices and store them as PNG images. This was revised in Week 3 to a **patient-level** sample converted to the team's shared 2.5D representation, because the 2.5D format requires all slices of a patient to be available together.

The conversion (`src/preprocessing/rsna_to_volumes.py`) was executed as a committed Kaggle notebook run, after an earlier interactive run terminated during the DICOM header scan.

| Item | Value |
|---|---|
| Series scanned | 21,744 |
| Usable series | 20,901 |
| Exclusion rule | Series with gaps along the z-axis, or with fewer than 10 slices |
| Series per patient | One (the longest usable series) |
| Random seed | 42 |
| Patients sampled | 350 (225 with haemorrhage, 125 without) |
| Slices | 11,130 (2,772 positive, 8,358 negative; 24.9% positive) |
| Patient split (train / validation / test) | 244 / 53 / 53 (70:15:15) |
| Positive-class weight (`pos_weight`) | 3.015 |
| Failed series during conversion | 0 |

## Preprocessing

The pixel pipeline matches that used for Seg-CQ500, except for the brain mask (see [`../methodology/preprocessing.md`](../methodology/preprocessing.md)). Because RSNA 2019 Intracranial Hemorrhage Detection provides no segmentation masks, the manifest columns `ich_pixels` and `ich_volume_ml` are set to `-1` (not available); these columns are not read by the model.

## Data quality issues and resolutions

| Issue | Resolution |
|---|---|
| Duplicate rows in `stage_2_train.csv` | Removed before sampling. |
| Some 12-bit images carry an incorrect rescale intercept, which saturates the slice | Corrected during conversion. |
| At least one unreadable DICOM file during the header scan | Logged and excluded. |
| Interrupted first conversion on Kaggle | Repeated as a committed notebook run. |
| A pandas error in the series-selection step (`choose_series`) | Fixed in `rsna_to_volumes.py` (commit `7ce168f`). |

## Checks performed

- No patient appears in more than one split.
- The positive slice rate was inspected for each split.
- Positive and negative slices were inspected visually.

## Limitations

- The sample contains a higher proportion of haemorrhage than clinical practice (approximately 14% of slices in the full dataset are positive, against 24.9% in the sample). Reported accuracy is therefore likely to overstate real-world performance.
- The brain mask is derived from a Hounsfield unit heuristic, whereas Seg-CQ500 uses expert brain masks. The two datasets are therefore trained and evaluated separately.
- Patients with several studies contribute only one series.
