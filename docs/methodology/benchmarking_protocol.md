# Benchmarking protocol

## Objective

To measure training and inference throughput of the same pipeline on CPU and on GPU. The aim is a controlled performance comparison, not maximal accuracy.

## Variables held constant

- Data sample and patient split (seed 42)
- Batch size (32)
- Model code and hyperparameters
- Code version (git commit recorded with each run)

## Measurements

Each run appends one row to `benchmarks/results/runs.csv` when `--bench-csv` is passed to `train.py` or `predict.py`. The row records seconds per epoch, samples per second, peak GPU memory where applicable, validation and test AUROC, and the software versions in use.

## Planned experiments

| No. | Experiment | Platform | Status |
|---|---|---|---|
| 1 | GPU training, 15 epochs, both models, both datasets | NVIDIA Tesla T4 (Google Colaboratory) | Three of four runs complete; ViT-Base on Seg-CQ500 pending |
| 2 | CPU training, reduced number of epochs, both models | OpenStack compute01 (64 vCPU) | Pending |
| 3 | CPU inference strong scaling at 1, 2, 4, 8, 16 and 32 threads | OpenStack compute01 | Pending |
| 4 | Data-loader worker sweep (optional), to identify input bottlenecks | GPU | Pending |

Each configuration is to be repeated three times, and the mean and standard deviation reported.

## Derived quantities

- **Speed-up** = GPU samples per second ÷ best CPU samples per second.
- **Parallel efficiency** = speed-up at *n* threads ÷ *n*, for the scaling experiment.

## Known limitation

CPU and GPU runs execute on different platforms (the OpenStack cluster and Google Colaboratory). Part of any measured speed-up may therefore reflect differences between platforms rather than the processor alone.
