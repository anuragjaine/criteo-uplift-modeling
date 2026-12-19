# Notebooks

## Current status

Notebooks 01–06 are the original exploratory Kaggle experiments. Notebooks 07–08 and the reusable `criteo_uplift` package provide the validated evaluation and targeting-policy workflow. The verified real-data evaluation used the **saved prediction artifacts**; it did not retrain the original models.

| Notebook | Purpose | Status and caution |
|---|---|---|
| `01-data-exploration-and-sampling.ipynb` | Sample creation and initial exploration | Original experiment; do not claim full 13.98M-row training |
| `02-eda-and-visualization.ipynb` | EDA and visualization | Original experiment; significant tests alone do not prove confounding |
| `03-baseline-correlational-ml.ipynb` | Original XGBoost baseline | Preserved for provenance; its original baseline artifact was rejected for misalignment |
| [`03-baseline-correlational-ml-corrected.ipynb`](03-baseline-correlational-ml-corrected.ipynb) | Corrected baseline workflow | Cells 4 and 11 corrected; use its corrected baseline from `results (4).zip` |
| `04-uplift-meta-learners.ipynb` | S-, T-, X-, and R-learner experiments | Original experimental outputs; validation ranking is handled separately in Notebook 07 |
| `05-causal-forests-and-dml.ipynb` | Causal forest and DML experiments | Original experimental outputs; segment labels and per-user intervals require caution |
| `06-deep-learning-dragonnet.ipynb` | DragonNet experiment | Original experimental outputs; no new training is claimed in the verified evaluation |
| `07-evaluation-qini-auuc.ipynb` | Four-file validation, model selection, metrics, deciles, intervals, and reports | Implemented and run on the corrected 629,082-row artifact set |
| `08-business-strategy-and-roi.ipynb` | Optional cost/value/budget policies and business bootstraps | Implemented; seed 44 aligns with the verified evaluation bootstrap |

## Run order

1. Use the corrected baseline artifact; do not reinstall the rejected baseline from `results.zip`.
2. Run Notebook 07 before Notebook 08.
3. Preserve the combined Parquet's validation-then-evaluation row order for tied-score read-back.
4. Supply genuine business inputs in Notebook 08, or leave monetary fields blank. The separate [illustrative INR scenarios](../docs/illustrative-roi-scenarios.md) are not real notebook configuration.

See the [Kaggle runbook](../docs/kaggle-runbook.md) for exact settings and the [methodology review](../docs/methodology.md) for causal and interpretation limitations.

## Verified outputs

- [Final exploratory evaluation report ZIP](https://drive.google.com/file/d/1iP_1RJaJPqz2FvL0SS1WhS9PZcAlpcbt/view?usp=drivesdk)
- [Complete project README and model results](../README.md#3-verified-exploratory-real-data-evaluation)
- [Illustrative ROI report](../docs/illustrative-roi-scenarios.md)
- [Artifact and storage guide](../reports/README.md)

The supplied holdout was already inspected during model development. All real-data results remain **exploratory**, and confirmation requires a fresh untouched holdout, fresh end-to-end run, external sample, or prospective experiment.
