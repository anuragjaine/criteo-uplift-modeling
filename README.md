# Criteo Uplift Modeling: Causal ML for Advertising Incrementality

An end-to-end portfolio project that compares conventional conversion prediction with causal machine-learning methods for ranking users by the incremental impact of advertising eligibility.

**Project owner:** Anurag Jain · M.Sc. Economics, IGIDR

**Repository status:** Core modelling notebooks exist. The held-out evaluation notebook, reusable evaluation utilities, prediction export, and Streamlit results dashboard are included on the portfolio-ready branch. The final evaluation notebook still needs to be run on the exported model predictions before empirical leaderboard values or business results can be reported.

## 1. Business question

A conversion-propensity model answers: “Who is likely to convert?” An uplift model asks: “For whom does advertising eligibility change the probability of conversion?”

These are different questions. A customer with a high natural conversion probability may convert without an ad; a customer with a lower baseline probability may be more responsive to advertising. The project compares standard predictive ranking against heterogeneous treatment-effect ranking.

## 2. Dataset and estimand

The project uses the Criteo Uplift Prediction Dataset v2.1. The official Criteo description reports 13,979,592 rows, 12 anonymized numerical features, a treatment-assignment share of approximately 85%, and an average conversion rate of approximately 0.292%.

Field interpretation is important:

- f0–f11: anonymized customer features.
- treatment: whether the advertiser was allowed to participate in the real-time-bidding auction for a user (1) or the user was assigned to control (0).
- exposure: whether the advertiser actually won the auction and showed an ad.
- conversion and visit: binary outcomes.

The primary estimand in this repository is the **intent-to-treat (ITT) effect of auction eligibility**, so treatment is the assignment variable. Exposure is not substituted for treatment: actual exposure occurs after assignment and is affected by auction outcomes. Estimating the effect of actual exposure would require a separate design and assumptions.

The file combines several incrementality tests and does not provide campaign identifiers or campaign-specific assignment probabilities. The evaluation code therefore uses the pooled treatment share as an approximation for inverse-propensity weighting. This is a benchmark analysis, not a campaign-specific causal estimate.

Dataset source and terms: Criteo AI Lab, Criteo Uplift Prediction Dataset — https://ailab.criteo.com/criteo-uplift-prediction-dataset/. The dataset is provided under CC BY-NC-SA 4.0. The repository's MIT licence applies to original code only; it does not relicense the Criteo data.

## 3. Methods implemented

| Stage | Methods / work |
|---|---|
| Data preparation | Chunked loading, stratified sampling, numeric downcasting, Parquet |
| Exploratory analysis | Feature distributions, assignment balance, rare-outcome analysis |
| Predictive benchmark | XGBoost conversion classifier |
| Causal meta-learners | S-Learner, T-Learner, X-Learner, R-Learner |
| Econometric / causal ML | Causal Forest, Linear DML, Causal Forest DML |
| Deep learning | DragonNet-style neural network with outcome and propensity heads |
| Evaluation | AUUC, Qini coefficient, cumulative gain, uplift at 10% / 20%, decile analysis |
| Business translation | Scenario-based incremental conversions, media cost, contribution, net profit and ROI |
| Interface | Streamlit dashboard for reviewing held-out model scores and scenario assumptions |

The baseline conversion-propensity score is included as a **non-causal ranking benchmark**; it is not described as a predicted treatment effect.

## 4. Repository structure

- notebooks/01-data-exploration-and-sampling.ipynb — data access and sample construction.
- notebooks/02-eda-and-visualization.ipynb — exploratory analysis.
- notebooks/03-baseline-correlational-ml.ipynb — predictive baseline.
- notebooks/04-uplift-meta-learners.ipynb — S/T/X/R meta-learners.
- notebooks/05-causal-forests-and-dml.ipynb — EconML methods.
- notebooks/06-deep-learning-dragonnet.ipynb — neural causal model.
- notebooks/07-evaluation-and-business-impact.ipynb — common held-out comparison and scenario economics.
- src/evaluation.py — Qini, AUUC, uplift-at-k and decile utilities.
- src/business.py — transparent policy-economics calculation.
- src/export_predictions.py — alignment-checked combination of notebook prediction artifacts.
- streamlit_app/app.py — interactive results dashboard.
- tests/test_evaluation.py — smoke tests for core evaluation functions.
- docs/methodology.md — estimand, metrics, assumptions and limitations.

Large datasets, prediction files and trained model binaries are intentionally excluded from Git. See .gitignore.

## 5. Reproducing the analysis

### Environment

Use Python 3.10 where possible. Create a virtual environment, then install requirements from the repository root. The causal-ML stack can be sensitive to platform and dependency versions; use a clean environment and consult the package documentation if a solver reports conflicts. For GPU training, install the PyTorch build that matches the available CUDA runtime.

### Data

Download the Criteo Uplift v2.1 data from the official Criteo AI Lab page. Do not commit the dataset to this repository. The original Kaggle notebooks currently expect the dataset in the Kaggle input directory at the path documented in each notebook. Update DATA_PATH if your Kaggle dataset mount differs.

### Run the modelling notebooks

Run notebooks 01–06 in order. Notebooks 03–06 create the following prediction artifacts in the Kaggle working directory:

- baseline_predictions.parquet
- meta_learner_predictions.parquet
- econml_predictions.parquet
- dragonnet_predictions.parquet

Download these four files and place them in artifacts/kaggle/ at the project root. They must come from the same deterministic sample and holdout split. The exporter checks the row counts, treatment labels and outcomes and stops if the artifacts are misaligned.

From the project root, run the prediction exporter with Python's module runner, then open notebook 07 and execute all cells. It creates model-comparison, decile, Qini-curve and business-scenario outputs in reports/. These files are ignored or treated as generated outputs; retain selected final figures/tables in reports/ if you want to publish them.

Run the dashboard with Streamlit from the project root. Upload data/model_predictions.parquet if it is not already available locally. The dashboard analyzes existing holdout scores; it does not create predictions from raw customer features.

Run the test suite with pytest from the project root.

## 6. How evaluation works

For a score-ranked population, the Qini implementation uses the inverse-propensity-weighted incremental outcome:

g_i = Y_i × [T_i / p − (1 − T_i) / (1 − p)]

where p is the pooled treatment-assignment share. Cumulative gains are calculated after ranking users from highest to lowest score. AUUC is the area under that gain curve. The Qini coefficient is the area between the model curve and a random-targeting line.

Uplift at k% reports the observed conversion-rate difference between assigned treatment and control among the top-ranked k% of the held-out sample. The reported normal-approximation confidence interval quantifies sampling uncertainty in that selected subgroup; it is not an individual treatment-effect confidence interval.

Because conversion is rare, subgroup estimates can be noisy. Always inspect treated/control counts and uncertainty, not only point estimates. Qini values are not directly comparable across different evaluation samples or incompatible definitions.

## 7. Business-impact assumptions

Criteo does not provide contribution margin per conversion or the advertiser's media cost in this dataset. The business calculator therefore asks the analyst to supply:

- contribution margin per incremental conversion;
- average media cost per selected / eligible user;
- fraction of the population selected for targeting.

Incremental conversions are estimated from the randomized treatment-control gap in the selected subgroup. Net contribution and ROI are scenario outputs under those monetary assumptions, not realized Criteo revenue or proven campaign ROI. Replace the illustrative values with business data and validate any targeting policy in a fresh randomized test before operational use.

## 8. Important limitations and quality checks

1. **Pooled experiments:** no campaign identifiers or campaign-specific randomization probabilities are supplied. The pooled assignment rate is an approximation for weighting.
2. **Treatment versus exposure:** the primary analysis estimates eligibility (ITT), not the treatment-on-the-treated effect of actual ad exposure.
3. **Anonymized features:** f0–f11 have no interpretable business labels; feature-level recommendations should not be given semantic names.
4. **Rare conversion outcome:** a conversion rate around 0.292% makes subgroup lifts imprecise. Report counts and confidence intervals.
5. **CATE is not observed per person:** individual potential outcomes are never jointly observed. Uplift scores are model estimates, not known customer truths.
6. **Model selection:** choosing the best model on the same holdout used for reporting introduces selection optimism. Treat notebook 07 as model development/evaluation; use a second untouched holdout or prospective randomized campaign for final confirmation.
7. **Segmentation labels:** “persuadable” or “do-not-disturb” are hypotheses implied by model scores, not directly observed customer types. Do not claim a segment is truly harmed by ads without reliable uncertainty-aware validation.
8. **Reproducibility:** the Kaggle notebooks save outputs in Kaggle's working directory. The export process is explicit because model binaries and prediction artifacts are not stored in Git.

## 9. References

1. Diemert, E., Betlei, A., Renaudin, C., & Amini, M. (2018). “A Large Scale Benchmark for Uplift Modeling.” AdKDD Workshop, KDD. Dataset page: https://ailab.criteo.com/criteo-uplift-prediction-dataset/
2. Künzel, S. R., Sekhon, J. S., Bickel, P. J., & Yu, B. (2019). “Metalearners for estimating heterogeneous treatment effects using machine learning.” PNAS, 116(10), 4156–4165.
3. Athey, S., Tibshirani, J., & Wager, S. (2019). “Generalized Random Forests.” Annals of Statistics, 47(2), 1148–1178.
4. Chernozhukov, V., et al. (2018). “Double/debiased machine learning for treatment and structural parameters.” The Econometrics Journal, 21(1), C1–C68.
5. Shi, C., Blei, D. M., & Veitch, V. (2019). “Adapting Neural Networks for the Estimation of Treatment Effects.” NeurIPS.

## Author

**Anurag Jain** — M.Sc. Economics, Indira Gandhi Institute of Development Research (IGIDR), Mumbai.

GitHub: https://github.com/anuragjaine
