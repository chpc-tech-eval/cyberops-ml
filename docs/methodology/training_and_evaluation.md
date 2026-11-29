# Training and evaluation

## Models

| Model | timm identifier | Type |
|---|---|---|
| ConvNeXt-Tiny | `convnext_tiny.fb_in22k_ft_in1k` | Convolutional network |
| ViT-Base | `vit_base_patch16_224` | Vision transformer |

Both models are pretrained on ImageNet and fine-tuned to classify each slice as containing haemorrhage or not. The same hyperparameters were used for both, so that differences in speed and accuracy reflect the architecture.

## Training configuration

| Setting | Value |
|---|---|
| Loss | Binary cross-entropy with logits, with `pos_weight` set to the negative-to-positive ratio of the training split |
| Optimiser | AdamW, learning rate 1 × 10⁻⁴, weight decay 1 × 10⁻² |
| Learning-rate schedule | Cosine annealing to 1 × 10⁻⁶ |
| Dropout | 0.2 |
| Epochs / batch size | 15 / 32 |
| Mixed precision | Automatic mixed precision (AMP) on GPU |
| Augmentation (training only) | Horizontal flip, rotation by multiples of 90°, ±5% intensity scaling |
| Random seed | 42 |
| Hardware | NVIDIA Tesla T4 on Google Colaboratory |

## Model selection

- The checkpoint with the highest **validation slice AUROC** is retained.
- The decision threshold is tuned on the validation set: thresholds from 0.10 to 0.90 are searched, and the one with the highest F1 score at a recall of at least 0.95 is chosen where such a threshold exists; otherwise the code falls back to the best available trade-off.

## Evaluation metrics (test split)

- **Slice level:** AUROC, accuracy, precision, recall (sensitivity), specificity, F1 score and the confusion matrix.
- **Patient level:** each patient is scored by the mean of their three highest slice probabilities (top-3 aggregation), from which patient accuracy and patient AUROC are computed.
- **Inference throughput:** slices processed per second.

## Observations from training

- All completed runs showed signs of overfitting before the final epoch. On RSNA 2019 Intracranial Hemorrhage Detection, validation loss began to rise from about epoch 7 for ConvNeXt-Tiny and from about epoch 5 for ViT-Base, while validation AUROC peaked between epochs 8 and 10. The evidence suggests increasing overconfidence in the later epochs; selection by validation AUROC limits the effect on the reported results.
- ViT-Base was not tuned separately. Vision transformers generally benefit from a lower learning rate and more training data, so its results are likely to understate what the architecture can achieve.
