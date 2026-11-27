# Preprocessing

## Pipeline overview

```
RSNA 2019 Intracranial Hemorrhage Detection (DICOM)
    └── src/preprocessing/rsna_to_volumes.py ─────────────────────┐
                                                                  ├──> volumes_25d/<patient>.npy + slice manifest
Seg-CQ500 + PhysioNet CT-ICH (NIfTI)                              │        └──> data/dataset.py ──> train.py / predict.py
    └── combining_datasets.py ──> preprocessing.py ───────────────┘
```

## Steps

1. **Conversion to Hounsfield units (HU).** DICOM pixel values are rescaled with the stored slope and intercept, including a correction for the known incorrect intercept on some 12-bit RSNA images. NIfTI volumes are already in HU.
2. **Brain mask.** Seg-CQ500 uses the expert brain masks supplied with the dataset. RSNA 2019 Intracranial Hemorrhage Detection and PhysioNet CT-ICH use a heuristic mask: soft tissue between −15 and 100 HU, followed by morphological opening, selection of the largest connected component and hole filling.
3. **Brain window.** Values are clipped to 0 to 80 HU, scaled to the range 0 to 1, and set to zero outside the brain mask.
4. **Resizing.** Each slice is resized to 224 × 224 pixels with bilinear interpolation.
5. **2.5D stacking.** Each slice is stacked with its neighbours above and below (z−1, z, z+1) to form the three input channels. Edge slices repeat themselves.
6. **Slice filtering.** Slices with fewer than 500 brain pixels are removed.
7. **Patient-level split.** All slices of a patient are assigned to exactly one of the training, validation and test sets (70:15:15, seed 42).

## Output format

Each patient is stored as one NumPy array of shape `(slices, 3, 224, 224)` in `float32`, accompanied by a slice manifest (CSV) recording the patient, split, slice index and label of every slice.

## Rationale

- **Shared representation.** A single format allows one data loader and one training script to serve both datasets, which reduces the risk of inconsistent results. The team's earlier PNG-based approach, which used three intensity windows (brain, subdural and bone) as channels, was discontinued for this reason.
- **2.5D input.** Stacking adjacent slices gives a two-dimensional ImageNet-pretrained network some three-dimensional context at negligible cost, and fills the three input channels without modifying the first layer.
- **Patient-level split.** Slices from one patient are highly similar. Distributing them across splits would place near-duplicate images in both training and test data and would inflate the reported performance.

## Limitation

Intensity information outside the 0 to 80 HU brain window, which is relevant to subdural and bone detail, is not retained.
