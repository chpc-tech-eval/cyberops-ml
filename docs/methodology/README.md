# Methodology

| Document | Contents |
|---|---|
| [`preprocessing.md`](preprocessing.md) | Conversion of both datasets into the shared 2.5D representation. |
| [`training_and_evaluation.md`](training_and_evaluation.md) | Models, training configuration, model selection and evaluation metrics. |
| [`benchmarking_protocol.md`](benchmarking_protocol.md) | How CPU and GPU performance is measured and compared. |

Both datasets pass through the same data loader (`data/dataset.py`), training script (`src/training/train.py`) and inference script (`src/inference/predict.py`). Holding the code constant across datasets and platforms is what makes the benchmark comparison fair.
