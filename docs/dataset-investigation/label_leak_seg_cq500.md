# Label leak in the Seg-CQ500 preprocessing

## What happened

In the original `combining_datasets.py`, voxels inside the haemorrhage mask were overwritten with a value of 250 HU:

```python
brain_only_ct = where(brain, clip(ct, 0, 80), -1000)
brain_only_ct = where(ich_mask, 250, brain_only_ct)   # the leak
```

After the 0 to 80 HU brain window was applied, every haemorrhage voxel became exactly 1.0 (maximum intensity), whereas genuine brain tissue and blood lie at intermediate values. The input image therefore contained the answer, and the model could identify haemorrhage from the injected values rather than from anatomy.

## Effect

- The affected ConvNeXt-Tiny run reported a test slice AUROC of approximately 0.98. This figure does not reflect genuine model performance and has been discarded, together with all other Seg-CQ500 accuracy results obtained before the correction.
- PhysioNet CT-ICH volumes were read from the raw CT and were not themselves altered, but because they were combined with Seg-CQ500 in one training set, the whole run was affected.
- Timing measurements from the affected runs remain valid, because the tensor shapes and computational workload were unchanged.

## Correction

1. `combining_datasets.py` now keeps the true Hounsfield unit values inside the brain. The haemorrhage location is held only in the label map and is used to derive `has_ich`, never as pixel values.
2. `preprocessing.py` raises an error if the haemorrhage voxels of a scan are constant or at or above 200 HU (`check_no_burned_in_labels`), so that files produced by the old code cannot be reused by accident.
3. `tests/test_no_label_leak.py` verifies both safeguards on a synthetic phantom.

The Seg-CQ500 pipeline was then rerun from the start. The corrected ConvNeXt-Tiny result (test slice AUROC 0.9307) is reported in [`../final-report/results_summary.md`](../final-report/results_summary.md).

## Lesson

A result that appears unusually strong for a small dataset should be treated as a prompt to inspect the input data before it is reported.
