# Run the real evaluation on Kaggle

## Current verified status

A corrected four-file set retrieved through Google Drive passed alignment validation and completed an **exploratory local evaluation on 629,082 rows**. The [final report ZIP](https://drive.google.com/file/d/1iP_1RJaJPqz2FvL0SS1WhS9PZcAlpcbt/view?usp=drivesdk) is verified as 645,578 bytes with 20 entries and SHA256:

```text
5be69f0b54866783e35b715d88b858cd55fee435b165c45e0ab116f89ad7bcd1
```

Generated outputs remain Git-ignored. The curated [illustrative ROI scenarios](illustrative-roi-scenarios.md) are published separately on GitHub and are not embedded in that Drive ZIP. Use this runbook to reproduce the evaluation where the corrected artifacts already exist.

**Prerequisite:** use Python 3.11 or newer. Current Streamlit dependencies do not support Python 3.10.

## 1. Required input files

Place these four files in one directory:

| File | Required score columns |
|---|---|
| `baseline_predictions.parquet` | `y_true`, `y_pred_proba`, `treatment` |
| `meta_learner_predictions.parquet` | `s_uplift`, `t_uplift`, `x_uplift`, `r_uplift`, `treatment`, `conversion` |
| `econml_predictions.parquet` | `cf_uplift`, `ldml_uplift`, `cfdml_uplift`, `treatment`, `conversion` |
| `dragonnet_predictions.parquet` | `dn_uplift`, `treatment`, `conversion` |

Optional EconML interval and DragonNet propensity columns are retained when present.

**Baseline correction:** do not use the original misaligned `results.zip` baseline. Use the corrected baseline from `results (4).zip`, generated with the same index-based split as Notebooks 04–06. The corrected file matched all three other artifacts row by row; its train/test indices are included for audit. Any future baseline must be retrained on the shared training indices rather than merely reordered or scored with the old model.

### Verified input identities

| File | SHA256 |
|---|---|
| `baseline_predictions.parquet` | `e97ed79348f0614de503aae8edfda4923d8573aeaf44b30fe2ad0893f7a8df7f` |
| `meta_learner_predictions.parquet` | `f3c775b4490cec2da2a1de90b5fd4096071e7c78a7f0904b3509784f1d3546fd` |
| `econml_predictions.parquet` | `66712baa6a9c59bdccfa1a35022cbc6a6b95ec538952e88dcd639eb3e87a984d` |
| `dragonnet_predictions.parquet` | `ef973ae24f0ea108fd68e344a04fd50996e4f357f0802fef19de3c3dec8e3000` |

The verified source archive `results (4).zip` has SHA256:

`0a7a8fcb83383a2c8eea8834d6a7f740341cefad4ea691fb7997b10402be167b`. Its 1,467,856 training indices and 629,082 test indices are unique, disjoint, and jointly cover all 2,096,938 sampled rows.

## 2. Option A: continue an existing Kaggle kernel

Use this when `/kaggle/working` already contains the four corrected files.

1. Download the **updated project branch from GitHub** and upload it to Kaggle as a **private dataset**. Do not use an older project ZIP that lacks the evaluation package or documentation fixes.
2. Add that dataset to the kernel and copy the code into the working directory, adjusting the dataset slug to your actual path:

   ```python
   !cp -r /kaggle/input/criteo-uplift-code/* /kaggle/working/
   %cd /kaggle/working
   ```

3. Install and test:

   ```python
   !pip install -e '.[dev]'
   !pytest -q
   ```

4. Run the verified evaluation command in [section 4](#4-verified-evaluation-command).
5. Open `notebooks/07-evaluation-qini-auuc.ipynb` if you prefer a notebook interface, then run all cells.

## 3. Option B: use a new Kaggle kernel

1. Add two private datasets: one containing the updated project code and one containing the four corrected prediction Parquet files.
2. Copy the code and predictions into `/kaggle/working`, adjusting both dataset slugs:

   ```python
   !cp -r /kaggle/input/criteo-uplift-code/* /kaggle/working/
   !cp /kaggle/input/criteo-predictions/*.parquet /kaggle/working/
   %cd /kaggle/working
   !pip install -e '.[dev]'
   ```

3. Run the same evaluation command as Option A.

The loader stops with a clear error if files are missing, schemas differ, row counts differ, scores are invalid, or treatment/outcome values are not aligned row by row.

## 4. Verified evaluation command

The published real-data run used validation fraction 0.5, seed 42, 100 bootstrap replicates, 95% intervals, top fractions 0.1 and 0.2, and 1,000 curve points. In a Kaggle notebook cell, run:

```python
!python scripts/run_evaluation.py \
  --prediction-dir /kaggle/working \
  --output-dir /kaggle/working/evaluation \
  --validation-fraction 0.5 \
  --bootstrap-samples 100 \
  --confidence-level 0.95 \
  --seed 42 \
  --top-fractions 0.1 0.2 \
  --curve-points 1000
```

For a local run, use the corresponding command in the [root README](../README.md#64-run-the-real-evaluation) or:

```bash
python scripts/run_evaluation.py --config configs/evaluation.yaml
```

The evaluation bootstrap covers the selected model only; it does not retrain any model.

## 5. Run the notebooks in order

1. Use the corrected Notebook 03 baseline artifact before evaluating Notebooks 04–06 outputs.
2. Run Notebook 07 to validate, select, evaluate, and generate reports.
3. Run Notebook 08 only after Notebook 07 succeeds.

The committed Notebook 07–08 files do not need to embed large real-data outputs. The verified generated reports are linked in the [root README](../README.md#quick-links) and [`reports/README.md`](../reports/README.md).

## 6. Business assumptions: real inputs vs. illustrations

After Notebook 07 succeeds:

1. Open Notebook 08.
2. Replace `cost_per_target=None` and `value_per_incremental_conversion=None` with **genuine business values**.
3. Set the currency and optional budget.
4. Run all cells. This writes `business_policy_summary.csv`, `business_policy_curve.csv`, and `business_run_metadata.json`.

Leave the values as `None` if genuine assumptions are unavailable. The pipeline will not invent ROI; its default currency is irrelevant while monetary calculation is disabled.

The [published INR scenarios](illustrative-roi-scenarios.md) use research-informed or plausible assumptions for illustration only. They are not real Kaggle configuration, observed business economics, or realized campaign results.

## 7. Reproducibility and read-back checks

- Preserve the combined Parquet's **validation-order followed by evaluation-order** rows. Stable ranking makes tied-score top-k and decile membership row-order dependent.
- Do not sort or shuffle `evaluation_predictions.parquet` before Notebook 08 or Streamlit read-back analysis.
- The evaluation and Notebook 08 business bootstrap both use seed **44** (`random_state + 2`) for the verified run.
- Check requested/successful/skipped bootstrap counts, strict JSON, input hashes, and saved CSV/Parquet read-back before sharing results.
- A fresh confirmatory claim requires a new untouched holdout or fresh end-to-end run; the verified run remains exploratory.

## 8. Share the small results, not the large dataset

Download or open these files from `/kaggle/working/evaluation`:

- `summary.md`
- `run_metadata.json`
- `selected_model_summary.json`
- `input_validation.json`
- `evaluation_metrics.csv`
- `selected_model_deciles.csv`
- `policy_summary.csv`
- `business_policy_summary.csv` when genuine monetary inputs are supplied
- generated figures under `figures/`

These small outputs are enough to update project documentation with reproducible results. Do not upload the large combined Parquet or raw dataset unless separately required. See [`reports/README.md`](../reports/README.md) for the verified Drive and GitHub artifact locations.

## 9. Compute guidance

- Start with `--bootstrap-samples 20` for a smoke test.
- Use 100 or more for preliminary reporting and more for final intervals if runtime permits.
- Increasing bootstrap replicates improves Monte Carlo stability but does not fix an inspected holdout or causal-identification limitations.
- Retraining the original causal/deep models is separate and may require substantially more CPU/GPU time.
