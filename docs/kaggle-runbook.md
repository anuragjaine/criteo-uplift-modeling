# Run the real evaluation on Kaggle

The original release archives could not be downloaded directly by the sandbox. A corrected four-file set was subsequently retrieved through Google Drive and completed an exploratory local evaluation; generated outputs remain Git-ignored. Use this runbook to reproduce the analysis where the original artifacts already exist.

**Prerequisite:** use Python 3.11 or newer. Current Streamlit dependencies do not support Python 3.10.

## Required input files

Place these four files in one directory:

| File | Required score columns |
|---|---|
| `baseline_predictions.parquet` | `y_true`, `y_pred_proba`, `treatment` |
| `meta_learner_predictions.parquet` | `s_uplift`, `t_uplift`, `x_uplift`, `r_uplift`, `treatment`, `conversion` |
| `econml_predictions.parquet` | `cf_uplift`, `ldml_uplift`, `cfdml_uplift`, `treatment`, `conversion` |
| `dragonnet_predictions.parquet` | `dn_uplift`, `treatment`, `conversion` |

Optional EconML interval and DragonNet propensity columns are retained when present.

**Baseline correction:** do not use the original misaligned `results.zip` baseline. Use the corrected baseline from `results (4).zip`, generated with the same index-based split as Notebooks 04–06. The corrected file matched all three other artifacts row by row; its train/test indices are included for audit. Any future baseline must be retrained on the shared training indices rather than merely reordered or scored with the old model.

## Option A: continue an existing Kaggle kernel

Use this when `/kaggle/working` already contains the four files.

1. Download the updated project from Arena and upload it to Kaggle as a **private dataset**. Kaggle accepts ZIP datasets even though this chat does not.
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

4. Run the evaluation:

   ```python
   !python scripts/run_evaluation.py \
     --prediction-dir /kaggle/working \
     --output-dir /kaggle/working/evaluation \
     --bootstrap-samples 100
   ```

5. Open `notebooks/07-evaluation-qini-auuc.ipynb` if you prefer a notebook interface, then run all cells.

## Option B: use a new Kaggle kernel

1. Add two private datasets: one containing the updated code and one containing the four prediction Parquet files.
2. Copy the code and predictions into `/kaggle/working`, adjusting both dataset slugs:

   ```python
   !cp -r /kaggle/input/criteo-uplift-code/* /kaggle/working/
   !cp /kaggle/input/criteo-predictions/*.parquet /kaggle/working/
   %cd /kaggle/working
   !pip install -e '.[dev]'
   ```

3. Run the same evaluation command as Option A.

The loader will stop with a clear error if files are missing, schemas differ, row counts differ, or treatment/outcome values are not aligned row by row.

## Business assumptions

After Notebook 07 succeeds:

1. Open Notebook 08.
2. Replace `cost_per_target=None` and `value_per_incremental_conversion=None` with real values.
3. Set the currency and optional budget.
4. Run all cells. This writes `business_policy_summary.csv`, `business_policy_curve.csv`, and `business_run_metadata.json`.

Leave the values as `None` if you do not have real assumptions. The pipeline will not invent ROI.

## Share the small results, not the large dataset

Download or open these files from `/kaggle/working/evaluation`:

- `summary.md`
- `run_metadata.json`
- `selected_model_summary.json`
- `evaluation_metrics.csv`
- `selected_model_deciles.csv`
- `policy_summary.csv`
- generated figures under `figures/`

You can paste `summary.md` and the selected-model JSON into the Arena chat. Those small outputs are enough to update the README and resume wording with real, reproducible results.

## Compute guidance

- Start with `--bootstrap-samples 20` for a smoke test.
- Use 100 or more for preliminary reporting and more for final intervals if runtime permits.
- The evaluation bootstrap covers the selected model only; it does not retrain any model.
- Retraining the original causal/deep models is separate and may require substantially more CPU/GPU time.
