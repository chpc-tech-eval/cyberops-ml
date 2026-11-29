# Final report

The final report is due on Sunday 29 November 2026. Its source (`report.md` or `report.tex`), its `figures/` folder and the exported `report.pdf` will be placed here.

The current summary of results is in [`results_summary.md`](results_summary.md).

## Outline

1. **Introduction.** Intracranial haemorrhage detection as an HPC workload; the objective of comparing CPU and GPU performance.
2. **Datasets.** Selection, sampling, splits, licensing and data quality (from [`../dataset-investigation/`](../dataset-investigation/README.md)).
3. **Method.** Preprocessing, models, training and evaluation (from [`../methodology/`](../methodology/README.md)).
4. **Infrastructure.** Cluster, GPU platform and software environment (from [`../infrastructure/`](../infrastructure/README.md)).
5. **Results.** (a) Benchmark tables and figures from `benchmarks/results/`; (b) model performance from the test predictions.
6. **Discussion.** Speed-up, scaling efficiency, bottlenecks, the label leak and its lessons, and the risk of the model learning dataset source rather than pathology.
7. **Limitations and future work.**
8. **Reproducibility.** Commit hash, exact commands and container recipe.

## Figures to prepare

- CPU and GPU throughput comparison (bar chart)
- CPU strong-scaling curve against thread count
- ROC curves for both models on both datasets
- Training and validation curves for each run
- Confusion matrices for each run
