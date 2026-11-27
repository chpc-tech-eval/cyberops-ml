# Seg-CQ500 and PhysioNet CT-ICH

## Sources

| | Seg-CQ500 | PhysioNet CT-ICH |
|---|---|---|
| Full name | Seg-CQ500 (haemorrhage segmentations for the qure.ai CQ500 head CT dataset) | Computed Tomography Images for Intracranial Hemorrhage Detection and Segmentation |
| Location | Zenodo record 8063221 | physionet.org/content/ct-ich |
| Annotations | Expert three-dimensional haemorrhage masks and expert brain masks | Haemorrhage masks (36 of 82 scans contain haemorrhage) |
| Brain mask used | Expert `brain.nii.gz` | Hounsfield unit threshold with hole filling |
| Access | Open download | PhysioNet account and executed data use agreement |

## Reason for combining the two sources

Seg-CQ500 consists almost entirely of patients with haemorrhage, which would leave a classifier with very few examples of normal scans. PhysioNet CT-ICH was therefore added as a source of patients without haemorrhage. It was uploaded to a private Kaggle dataset and preprocessed together with Seg-CQ500.

## Combined cohort

| Item | Value |
|---|---|
| Patients | 126 (87 with haemorrhage, 39 without) |
| Slices | 11,882 |
| Split | Patient level, 70:15:15, stratified by normal versus haemorrhage, seed 42 |
| Test set | 18 patients, 2,262 slices |
| Positive-class weight (`pos_weight`) | 2.116 |

## Label leak

A label leak was identified and corrected in the Seg-CQ500 preprocessing during Week 4. All results obtained before the correction have been discarded. See [`label_leak_seg_cq500.md`](label_leak_seg_cq500.md).

## Limitations

- Most positive patients come from Seg-CQ500 and most negative patients from PhysioNet CT-ICH. The two sources also differ in brain mask method and scanner. The model may consequently learn features of the source dataset in addition to features of haemorrhage. Slice-level negatives within Seg-CQ500 patients reduce, but do not remove, this risk.
- The test set contains only 18 patients, so patient-level results carry wide uncertainty.
