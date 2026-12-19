# Methodology, metric definitions, and review of the original notebooks

## 1. Status of the evidence

Notebooks 02–06 contain executed experimental outputs, but the original holdout was inspected during model development and comparison. The new pipeline splits the supplied predictions into validation and final-evaluation partitions to make model selection explicit. This is useful **exploratory** analysis; it does not recreate an untouched confirmatory holdout.

The corrected four-file set has completed an exploratory evaluation on **629,082 rows**, with 314,541 validation and 314,541 final-evaluation rows. Validation Qini selected `xgboost_classifier`; this is a correlational conversion-probability ranking, not a causal uplift estimate. The [final report ZIP](https://drive.google.com/file/d/1iP_1RJaJPqz2FvL0SS1WhS9PZcAlpcbt/view?usp=drivesdk) and the [root README](../README.md#3-verified-exploratory-real-data-evaluation) contain the verified metrics, intervals, hashes, and artifact details.

A confirmatory analysis requires a fresh end-to-end split created before model tuning, with preprocessing fitted only on training data, hyperparameters selected on validation data, and the final holdout evaluated once. An external validation sample or a prospective A/B test would provide stronger evidence.

## 2. Input alignment

The four original artifacts do not contain a shared user identifier. The loader therefore:

1. Requires every expected file and column.
2. Requires binary treatment/outcome values and finite model scores.
3. Requires equal row counts.
4. Compares treatment and outcome values at every row across all four files.
5. Refuses to combine the files if any value differs.

Row-order alignment is an assumption, not proof of user-level identity. A future training pipeline should save a stable `row_id` with every prediction artifact.

In the verified run, the original baseline failed this check and was rejected. The corrected baseline from `results (4).zip` matched all three other artifacts exactly on treatment and outcome across 629,082 rows. Its train/test indices were also verified as unique, disjoint, and covering all 2,096,938 sampled rows. The supplied joint treatment/outcome counts are `(0,0)=94,179`, `(0,1)=183`, `(1,0)=533,068`, and `(1,1)=1,652`. This resolves the observed split mismatch but does not turn row-order equality into proof of user identity. Full archive and prediction-file SHA256 hashes are recorded in the [root README](../README.md#31-input-validation-and-split-integrity) and the report's `run_metadata.json`.

## 3. Ranking metrics

For a model score sorted from highest to lowest, define at top-k:

- `n_t(k)`, `n_c(k)`: treated and control user counts.
- `y_t(k)`, `y_c(k)`: treated and control conversion counts.
- `r_t(k) = y_t(k) / n_t(k)` and `r_c(k) = y_c(k) / n_c(k)`.

### Uplift at k

```text
uplift@k = r_t(k) - r_c(k)
```

The pipeline uses the overall top-k users, not separate top-k slices within each treatment group. It reports group counts alongside the estimate. Decile 1 is the highest-scored decile.

### Qini curve

The implementation mirrors `scikit-uplift`:

```text
Q(k) = y_t(k) - y_c(k) * n_t(k) / n_c(k)
```

### Uplift curve

```text
U(k) = k * (r_t(k) - r_c(k))
```

For area calculations, both axes are scaled per user: `x = k / N`, `q = Q(k) / N`, and `u = U(k) / N`.

### Normalized Qini coefficient and AUUC

For either curve:

```text
normalized score =
    (model area - random-diagonal area) /
    (perfect-model area - random-diagonal area)
```

- `qini_coefficient` is this normalized score for the Qini curve.
- `auuc` is this normalized score for the uplift curve. It is **normalized AUUC**, not raw area.
- `qini_area` and `uplift_area` retain the raw per-user areas for auditability.

The implementation is tested against `scipy`/scikit-learn area calculations and directly against `scikit-uplift` curves and normalized scores, including tied scores. Normalized values can be unstable or misleading when the perfect-model denominator is near zero. Always inspect raw areas, curves, group counts, and intervals.

## 4. Validation, selection, and uncertainty

1. The supplied rows are split with joint treatment/outcome stratification.
2. Every model is evaluated on the validation partition.
3. The selected model maximizes validation Qini; ties are broken by AUUC and then model name.
4. All models are shown on the final partition, with the validation-selected model flagged.
5. Row-bootstrap resampling with replacement is applied to the final partition for the selected model.
6. Percentile intervals are reported only from successful replicates; requested, successful, and skipped counts are saved.

Bootstrap intervals quantify row-sampling variability conditional on the supplied predictions. They do not capture all model, identification, or deployment uncertainty. Increasing bootstrap replicates improves Monte Carlo stability but does not fix a biased design.

**Tied-score reproducibility:** ranking uses a stable sort, so row order within tied scores can change top-k counts and decile membership. `evaluation_predictions.parquet` therefore stores validation-split order followed by evaluation-split order. Do not sort or shuffle that artifact before read-back analysis in Notebook 08 or Streamlit. A regression test with heavily tied scores verifies that saved metrics, deciles, and policy estimates reproduce exactly. Notebook 08 uses the same bootstrap seed as Notebook 07 (`random_state + 2`), so unchanged business assumptions reproduce both point estimates and intervals.

## 5. Targeting-policy and ROI formulas

For a selected top-k policy:

```text
incremental conversions = k * (r_t(k) - r_c(k))
ad cost                  = k * cost per targeted user
incremental value        = incremental conversions * value per incremental conversion
net incremental value    = incremental value - ad cost
ROI                      = net incremental value / ad cost
```

This estimates treating all selected users versus treating none of them. A budget caps `k` at `floor(budget / cost_per_target)`. Monetary fields remain blank when assumptions are missing. All monetary outputs are scenario calculations, not realized campaign results.

The [published illustrative INR scenarios](illustrative-roi-scenarios.md) are a separate, explicitly assumption-driven analysis. They do not change the pipeline's null defaults or constitute verified business inputs. Their base-case intervals cross zero, and their economic-assumption uncertainty is not included in the row-bootstrap intervals.

## 6. Causal assumptions to verify

- **Treatment assignment:** document whether assignment was randomized and how the 85/15 split arose.
- **Consistency and no interference:** one user's treatment must not change another user's outcome.
- **Unconfoundedness:** if assignment was not randomized, all relevant confounders must be measured and adjusted for.
- **Positivity:** both treatment groups need adequate support throughout the score distribution, not only overall.
- **Feature timing:** predictors must be pre-treatment. The current model notebooks use `f0`–`f11` and exclude `exposure`, `treatment`, `visit`, and `conversion` from the feature matrix.
- **Rare outcomes:** small control-group conversion counts can produce extreme decile estimates.

## 7. Specific review of notebooks 02–06

1. **KS tests are not proof of confounding.** With about 2.1M rows, tiny distribution differences can produce very small p-values. Review the assignment mechanism and effect sizes/standardized balance instead of interpreting 11 significant tests as proof of selection bias.
2. **A raw treatment-control difference is not automatically non-causal.** Its interpretation depends on the assignment mechanism. The notebook's statement that it necessarily mixes correlation and causation is too strong.
3. **ATE similarity is not a model-selection rule.** Selecting X-Learner because its ATE is closer to the naive ATE, or because a method is theoretically robust, does not establish better user ranking. Validation Qini/AUUC and policy performance are required.
4. **Some segment labels conflict with observed results.** In the saved X-Learner output, the bottom 10% labeled “Do-Not-Disturb” has measured uplift of approximately **+0.2534 pp**. DragonNet's corresponding bottom decile has approximately **+0.0919 pp**. These labels are not validated findings.
5. **Predicted sign is not observed segment membership.** A negative predicted CATE does not by itself prove that ads harm a user. Business labels require observed validation and uncertainty analysis.
6. **Per-user intervals need careful interpretation.** A CATE interval is not an interval for an individual's realized conversion outcome. Targeting only users with `CI > 0` also raises multiple-testing and policy-validation concerns.
7. **Extreme scores require diagnostics.** Very large positive/negative uplift estimates can reflect extrapolation or unstable outcome models. Review calibration, support, and sensitivity rather than presenting the extrema as realistic customer effects.
8. **Some subsampling comments are inaccurate.** Random row selection is described as stratified in parts of notebooks 04–05. Future training code should use explicit joint treatment/outcome stratification and record realized counts.
9. **Environment documentation must match execution.** Saved outputs and the original README/requirements differ in package versions and GPU descriptions (for example, T4 output versus P100 documentation). Record the actual environment in `run_metadata.json`.
10. **No saved error output is not reproducibility.** Hard-coded Kaggle paths, notebook-installed packages, and absent artifacts prevent a clean local rerun. The new CLI, configuration, file hashes, and software metadata address this for evaluation.

## 8. Resume-safe claims and current artifact status

A real but **exploratory** evaluation has been run on the corrected, aligned 629,082-row artifact set. Describe it as exploratory real-data evaluation, identify the validation design and correlational XGBoost baseline precisely, and report the saved intervals alongside point estimates. The [root README](../README.md) contains the complete model table and [resume-ready wording](../README.md#11-resume-ready-project-wording).

[Illustrative INR ROI scenarios](illustrative-roi-scenarios.md) are now published with explicit cost, conversion-value, currency, and budget assumptions. They may be described only as planning scenarios: the base-case point estimates are positive but their intervals cross zero. Actual monetary ROI still requires genuine business inputs. Do not claim improved or realized ROI, production deployment, reliable customer-segment identification, confirmatory causal proof, or full-data training. Confirmation requires a fresh untouched holdout, fresh end-to-end run, external sample, or prospective experiment.
