# Results summary

All results below were obtained on an NVIDIA Tesla T4 GPU (Google Colaboratory) with the configuration described in [`../methodology/training_and_evaluation.md`](../methodology/training_and_evaluation.md): 15 epochs, batch size 32, automatic mixed precision, selection of the best epoch by validation slice AUROC and a decision threshold tuned on the validation set. Seg-CQ500 results obtained before the correction of the label leak are excluded (see [`../dataset-investigation/label_leak_seg_cq500.md`](../dataset-investigation/label_leak_seg_cq500.md)).

## Slice-level test performance

| Dataset | Model | AUROC | Accuracy | Precision | Recall | Specificity | F1 |
|---|---|---|---|---|---|---|---|
| Seg-CQ500 + PhysioNet CT-ICH | ConvNeXt-Tiny | 0.9307 | 0.8665 | 0.7137 | 0.8485 | 0.8732 | 0.7753 |
| Seg-CQ500 + PhysioNet CT-ICH | ViT-Base | Pending | Pending | Pending | Pending | Pending | Pending |
| RSNA 2019 Intracranial Hemorrhage Detection | ConvNeXt-Tiny | 0.9240 | 0.8811 | 0.7335 | 0.7892 | 0.9099 | 0.7603 |
| RSNA 2019 Intracranial Hemorrhage Detection | ViT-Base | 0.9176 | 0.8670 | 0.6921 | 0.7990 | 0.8884 | 0.7418 |

Specificity is calculated from the confusion matrices below.

## Confusion matrices (test slices)

| Dataset | Model | Test slices | TN | FP | FN | TP |
|---|---|---|---|---|---|---|
| Seg-CQ500 + PhysioNet CT-ICH | ConvNeXt-Tiny | 2,262 | 1,439 | 209 | 93 | 521 |
| RSNA 2019 Intracranial Hemorrhage Detection | ConvNeXt-Tiny | 1,707 | 1,182 | 117 | 86 | 322 |
| RSNA 2019 Intracranial Hemorrhage Detection | ViT-Base | 1,707 | 1,154 | 145 | 82 | 326 |

## Patient-level test performance (top-3 aggregation)

| Dataset | Model | Patients correct | Patient AUROC |
|---|---|---|---|
| Seg-CQ500 + PhysioNet CT-ICH | ConvNeXt-Tiny | 18 / 18 | Not reported (18 test patients) |
| RSNA 2019 Intracranial Hemorrhage Detection | ConvNeXt-Tiny | 45 / 53 | 0.9211 |
| RSNA 2019 Intracranial Hemorrhage Detection | ViT-Base | 42 / 53 | 0.9350 |

## Training and inference speed (NVIDIA Tesla T4)

| Dataset | Model | Time per epoch | Best epoch | Threshold | Inference (slices/s) |
|---|---|---|---|---|---|
| Seg-CQ500 + PhysioNet CT-ICH | ConvNeXt-Tiny | ~55 s | 8 | Recorded in checkpoint | 169.0 |
| RSNA 2019 Intracranial Hemorrhage Detection | ConvNeXt-Tiny | ~58 s | 10 | 0.85 | 149.5 |
| RSNA 2019 Intracranial Hemorrhage Detection | ViT-Base | ~104 s | 9 | 0.75 | 69.0 |

## CPU benchmarks

Pending. CPU training and inference runs on the OpenStack cluster (compute01, 64 vCPU) have not yet been performed; see [`../methodology/benchmarking_protocol.md`](../methodology/benchmarking_protocol.md).

## Interpretation

- **Comparable accuracy across datasets.** ConvNeXt-Tiny reached a slice AUROC of 0.93 on Seg-CQ500 with PhysioNet CT-ICH and 0.92 on RSNA 2019 Intracranial Hemorrhage Detection. That two independently collected datasets give similar results suggests the pipeline generalises reasonably, although the possibility of source-dataset shortcuts in the combined cohort remains (see the limitations below).
- **ConvNeXt-Tiny versus ViT-Base.** On RSNA 2019 Intracranial Hemorrhage Detection, ConvNeXt-Tiny achieved higher slice AUROC, accuracy, precision and F1, and correctly classified more patients (45 against 42 of 53). ViT-Base achieved slightly higher recall and patient AUROC, but produced more false positives on normal slices. Since ViT-Base was not tuned separately, the evidence supports ConvNeXt-Tiny as the stronger model under the shared configuration rather than in general.
- **Computational cost.** ViT-Base took approximately 1.8 times as long per training epoch and ran inference at less than half the throughput of ConvNeXt-Tiny on the same GPU. This difference is directly relevant to the benchmarking objective.
- **Missed cases.** On RSNA 2019 Intracranial Hemorrhage Detection, most false negatives of ConvNeXt-Tiny involved small haemorrhages.

## Limitations

- The Seg-CQ500 with PhysioNet CT-ICH test set contains only 18 patients; the 18 of 18 patient-level result should not be generalised.
- Both samples contain a higher proportion of haemorrhage than clinical practice, so accuracy is likely to overstate real-world performance.
- No confidence intervals are yet reported; bootstrap intervals at patient level can be computed with `src/evaluation/evaluate_predictions.py`.
- Each configuration has so far been run once; the benchmarking protocol calls for three repetitions.
