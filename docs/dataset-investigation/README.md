# Dataset investigation

This section records how the project's datasets were identified, selected, obtained and verified. The dataset research and the preparation of the RSNA 2019 Intracranial Hemorrhage Detection sample were carried out by Lina-Stacey.

| Document | Contents |
|---|---|
| [`dataset_selection.md`](dataset_selection.md) | The search for suitable data, the adoption of a proxy task, and the reasoning behind the final choice of datasets. |
| [`rsna_2019_intracranial_hemorrhage_detection.md`](rsna_2019_intracranial_hemorrhage_detection.md) | Source, sampling, conversion and quality checks for the primary dataset. |
| [`seg_cq500_and_physionet_ct_ich.md`](seg_cq500_and_physionet_ct_ich.md) | Source, composition and preparation of the secondary cohort. |
| [`label_leak_seg_cq500.md`](label_leak_seg_cq500.md) | The label leak identified in the Seg-CQ500 preprocessing, its effect and its correction. |

## Summary of the datasets used

| | RSNA 2019 Intracranial Hemorrhage Detection | Seg-CQ500 with PhysioNet CT-ICH |
|---|---|---|
| Role | Primary dataset | Secondary dataset |
| Patients | 350 (225 with haemorrhage, 125 without) | 126 (87 with haemorrhage, 39 without) |
| Slices | 11,130 (2,772 positive, 8,358 negative) | 11,882 |
| Patient split (train / validation / test) | 244 / 53 / 53 | 70:15:15 |
| Positive-class weight (`pos_weight`) | 3.015 | 2.116 |
| Labels | Slice-level radiologist labels | Expert three-dimensional haemorrhage masks |

## Licensing and data handling

- **RSNA 2019 Intracranial Hemorrhage Detection:** Kaggle competition rules; non-commercial research use only; redistribution is prohibited.
- **Seg-CQ500:** annotation masks under CC BY 4.0; the underlying scans remain subject to the qure.ai CQ500 terms.
- **PhysioNet CT-ICH:** access requires a PhysioNet account and an executed data use agreement. The copy used for preprocessing is held in a private Kaggle dataset.

No patient imaging data is committed to this repository. Only code, documentation, aggregate counts and results are stored here.
