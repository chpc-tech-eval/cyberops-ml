# Documentation

This folder contains the written record of the CyberOps project for the Centre for High Performance Computing (CHPC) Student Cluster Competition 2026. The project measures the performance of a deep learning pipeline for intracranial haemorrhage detection on head computed tomography (CT) when it is executed on a GPU and on CPUs. Diagnostic accuracy is reported, but the principal objective is high performance computing (HPC) benchmarking.

## Contents

| Folder | Purpose |
|---|---|
| [`dataset-investigation/`](dataset-investigation/README.md) | How the datasets were searched for, selected, obtained, sampled and checked. |
| [`methodology/`](methodology/README.md) | Preprocessing, model training, evaluation and the benchmarking protocol. |
| [`infrastructure/`](infrastructure/README.md) | The OpenStack cluster, the GPU platforms and the software environment. |
| [`final-report/`](final-report/README.md) | The results summary and the outline of the final report. |
| `literature-review/` | The literature review and the articles on which it draws. |

## Current status (Week 4)

| Work item | Status |
|---|---|
| Dataset selection and preparation | Complete |
| ConvNeXt-Tiny on Seg-CQ500 with PhysioNet CT-ICH | Complete |
| ConvNeXt-Tiny on RSNA 2019 Intracranial Hemorrhage Detection | Complete |
| ViT-Base on RSNA 2019 Intracranial Hemorrhage Detection | Complete |
| ViT-Base on Seg-CQ500 with PhysioNet CT-ICH | Pending |
| CPU benchmarks on the OpenStack cluster | Pending |
| Final report | In progress |

## Conventions

- Datasets are referred to by their full names: RSNA 2019 Intracranial Hemorrhage Detection, Seg-CQ500, and PhysioNet Computed Tomography Images for Intracranial Hemorrhage Detection and Segmentation (abbreviated to PhysioNet CT-ICH after first use).
- Every reported number is taken from a logged run. Values that have not yet been measured are marked as pending.
- No patient imaging data is stored in this repository; the data-use terms of every dataset prohibit redistribution.
