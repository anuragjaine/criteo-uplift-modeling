# Criteo Uplift Modeling

**Causal machine learning experiments for incremental advertising impact, now with a reproducible evaluation and targeting-policy pipeline.**

[![Python](https://img.shields.io/badge/Python-3.11%2B-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-experimental-red.svg)](https://pytorch.org/)
[![EconML](https://img.shields.io/badge/EconML-experimental-purple.svg)](https://econml.azurewebsites.net/)
[![CausalML](https://img.shields.io/badge/CausalML-experimental-black.svg)](https://github.com/uber/causalml)
[![Status](https://img.shields.io/badge/Status-Exploratory%20real--data%20run-yellow.svg)]()
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

> **Current status:** notebooks 01–06 contain original modeling experiments. A corrected four-file artifact set has passed row-alignment validation and completed an **exploratory real-data run on 629,082 rows**. The evaluation package, Notebooks 07–08, tests, and Streamlit policy simulator are implemented. Generated evaluation outputs remain in the Git-ignored `reports/generated/` directory. [Illustrative INR ROI scenarios](docs/illustrative-roi-scenarios.md) are now published with explicit assumptions; they are not measured business economics or realized ROI. Actual business ROI and confirmatory validation on a fresh holdout remain pending.

## Project question

Standard conversion modeling predicts **who will convert**. Uplift modeling asks a different question:

> **Which users convert because of the ad?**

The original analysis uses Criteo's anonymized uplift dataset and a saved sample of **2,096,938 rows** from approximately 13.98M rows. In that sample, the saved EDA reports an 85/15 treatment/control split and a 0.292% conversion rate. These rare outcomes make ranking validation and uncertainty analysis essential.

## Implemented vs. pending

| Component | Status |
|---|---|
| Original EDA, XGBoost baseline, meta-learners, EconML models, DragonNet notebooks | Experimental outputs in notebooks 01–06 |
| Four-file schema and row-alignment validation | Implemented and verified on the corrected 629,082-row artifact set |
| Validation/final holdout split and validation-based model selection | Implemented and tested |
| Qini, normalized AUUC, raw areas, uplift@10%/20%, deciles | Implemented; cross-checked against `scikit-uplift` |
| Selected-model row-bootstrap intervals | Implemented; 100/100 real-data replicates succeeded |
| Optional cost/value/budget policy simulation | Implemented and tested; real business inputs remain user-controlled |
| Notebook 07 evaluation and Notebook 08 business scenarios | Implemented; exploratory real-data outputs generated locally |
| Illustrative INR ROI scenarios | [Published with explicit research-informed assumptions](docs/illustrative-roi-scenarios.md); not actual business results |
| Reusable `src/criteo_uplift` package, CLI, configuration, file hashes | Implemented |
| Streamlit targeting-policy dashboard | Implemented; synthetic demo and real generated-file rendering verified |
| Real Criteo Qini/AUUC/uplift results | **Exploratory run complete**; see the latest local results below |
| Real monetary ROI | **Not established**; actual cost, conversion value, currency, and budget remain unverified |
| Live scoring of new users in Streamlit | Not implemented; the app evaluates saved holdout predictions |

## Latest local real-data run

The corrected baseline from `results (4).zip` matches the meta-learner, EconML, and DragonNet files exactly on treatment and outcome at every row. The train/test indices are unique, disjoint, and cover all 2,096,938 sampled rows. The rejected original baseline is preserved separately and was not used.

- **Rows:** 629,082 total; 314,541 validation and 314,541 final evaluation.
- **Selection:** maximum validation Qini, then AUUC and model name.
- **Selected score:** `xgboost_classifier`. This is a correlational conversion-probability ranking, not a causal uplift estimate.
- **Uncertainty:** 100 row-bootstrap replicates on the final partition; all succeeded.

| Final-partition metric | Estimate | 95% row-bootstrap interval |
|---|---:|---:|
| Normalized Qini | 0.173545 | [0.090548, 0.265196] |
| Normalized AUUC | 0.005644 | [0.003026, 0.008361] |
| Uplift at top 10% | +0.7669 pp | [+0.2530, +1.2169] pp |
| Uplift at top 20% | +0.4756 pp | [+0.2505, +0.6915] pp |

The corresponding estimated incremental conversions are **241.23** at top 10% and **299.21** at top 20%. These are observed holdout policy estimates, not realized campaign results. Full tables, curves, deciles, input hashes, and intervals are in `reports/generated/summary.md` and `reports/generated/selected_model_summary.json`; generated reports remain ignored by Git.

For explicitly assumed INR cost, conversion value, and budget scenarios with net-ROI formulas and intervals, see **[Illustrative ROI scenarios](docs/illustrative-roi-scenarios.md)**. These are planning calculations, not observed monetization.

**This remains exploratory because the supplied holdout was already inspected during model development.** The intervals quantify row-sampling variability, not all causal or model uncertainty.

## Quickstart

### 1. Install and test

Use **Python 3.11 or newer**; current Streamlit releases do not support Python 3.10.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[dev]'
pytest
ruff check src tests scripts streamlit_app
```

`requirements.txt`, `requirements-dev.txt`, and `requirements-training.txt` provide alternative installation entry points. `requirements-lock.txt` records the exact versions used for the local test and evaluation runs. Evaluating existing predictions does not require the heavy training stack.

### 2. Run a synthetic end-to-end demo

```bash
make demo
```

This writes ignored files under `reports/demo/`. **Synthetic outputs are software tests, not Criteo results and must not be used on a resume.**

### 3. Open the dashboard

```bash
streamlit run streamlit_app/app.py --server.address 0.0.0.0 --server.port 8501
```

The default source is a clearly labeled synthetic demo. To analyze real outputs, choose **Local generated file** after Notebook 07 or upload the generated `evaluation_predictions.parquet`.

## Run the real evaluation

Place these files in `data/predictions/`:

- `baseline_predictions.parquet`
- `meta_learner_predictions.parquet`
- `econml_predictions.parquet`
- `dragonnet_predictions.parquet`

Then run:

```bash
python scripts/run_evaluation.py --config configs/evaluation.yaml
```

For Kaggle paths and dataset-setup instructions, see **[`docs/kaggle-runbook.md`](docs/kaggle-runbook.md)**. The loader stops safely if files are missing, schemas are invalid, row counts differ, or treatment/outcome values are not aligned row by row.

To add real business assumptions, edit the `business` section of `configs/evaluation.yaml` or rerun Notebook 08 with:

- cost per targeted user;
- value per incremental conversion;
- currency;
- optional total budget.

If these values are missing, the pipeline reports incremental outcomes and leaves monetary ROI blank.

## Evaluation design

1. Validate and combine the four prediction files.
2. Split the supplied holdout into joint treatment/outcome-stratified validation and final-evaluation partitions.
3. Compare every model on validation and select by Qini, then AUUC, then model name for deterministic ties.
4. Report all models on the final partition and flag the validation-selected model.
5. Bootstrap rows on the final partition for the selected model and report percentile intervals.
6. Save deciles, policy curves, strict-JSON metadata, input hashes, software versions, and figures. Preserve validation-then-evaluation split order in the combined Parquet so tied-score top-k and decile results reproduce on read-back.

**Limitation:** the original holdout was already inspected in notebooks 03–06. The new split is exploratory, not a pristine confirmatory test. A fresh end-to-end holdout or external/prospective validation is required for confirmation.

### Metric definitions

- `qini_coefficient`: normalized Qini area above the random diagonal divided by the perfect-model area above that diagonal.
- `auuc`: the analogous **normalized** area under the uplift curve; it is not raw AUUC.
- `qini_area` and `uplift_area`: raw per-user areas for auditability.
- `uplift_at_k`: treatment conversion rate minus control conversion rate among the overall highest-scored top-k users.
- `incremental_conversions`: top-k count multiplied by that observed rate difference.

See **[`docs/methodology.md`](docs/methodology.md)** for formulas, assumptions, bootstrap details, and ROI definitions. Normalized metrics can be unstable when perfect-model denominators are near zero; inspect raw areas, curves, counts, and intervals alongside them.

## Generated outputs

Notebook 07 / the CLI writes to `reports/generated/` locally or `/kaggle/working/evaluation` on Kaggle:

```text
validation_metrics.csv
evaluation_metrics.csv
selected_model_metrics.csv
selected_model_summary.json
deciles.csv
selected_model_deciles.csv
curves.csv
policy_curve.csv
policy_summary.csv
business_policy_summary.csv
business_policy_curve.csv
business_run_metadata.json
evaluation_predictions.parquet
input_validation.json
run_metadata.json
summary.md
figures/
```

Generated reports and local prediction artifacts are ignored by Git. The curated [illustrative ROI report](docs/illustrative-roi-scenarios.md) and its small scenario tables are tracked separately under `docs/`.

## Repository structure

```text
criteo-uplift-modeling/
├── configs/                 # Local and Kaggle YAML configuration
├── docs/
│   ├── methodology.md       # Metrics, assumptions, and review of notebooks 02–06
│   ├── kaggle-runbook.md    # Real-data execution instructions
│   └── illustrative-roi-scenarios.md  # Assumption-labeled INR planning scenarios
├── notebooks/
│   ├── 01–06                # Original experimental notebooks
│   ├── 07-evaluation-qini-auuc.ipynb
│   └── 08-business-strategy-and-roi.ipynb
├── scripts/                 # CLI and synthetic-data wrappers
├── src/criteo_uplift/
│   ├── business.py          # Policy and optional ROI calculations
│   ├── config.py            # Validated dataclass/YAML configuration
│   ├── demo.py              # Clearly labeled synthetic data
│   ├── evaluation.py        # Ranking, curves, metrics, deciles, bootstrap utilities
│   ├── io.py                # Schema and row-alignment validation
│   ├── pipeline.py          # End-to-end orchestration
│   └── reporting.py         # Strict JSON, Markdown, and figures
├── streamlit_app/app.py     # Exploratory policy simulator
├── tests/                   # Unit, integration, notebook, and app tests
├── pyproject.toml
└── README.md
```

## Methodology corrections to the original notebooks

The original experiments remain useful, but several interpretations should not be presented as validated findings:

- Significant KS tests on 2.1M rows do not by themselves prove confounding.
- ATE similarity to the naive difference is not a model-selection criterion.
- Some bottom-decile groups labeled “Do-Not-Disturb” have positive observed uplift in the saved outputs.
- Predicted uplift sign and per-user CATE intervals do not prove individual customer behavior.
- Random subsampling described as stratified should be corrected in future training code.
- Saved package versions/hardware and the original documentation do not fully match.

See the methodology review for exact details and saved-output examples.

## Resume wording with exploratory real results

**Criteo Uplift Modeling — Causal Machine Learning _(Exploratory Evaluation Complete; Illustrative ROI Published; Confirmatory Validation Pending)_**
`Python · Pandas · XGBoost · CausalML · EconML · PyTorch · Streamlit`

- Created a 2.10M-row sample from Criteo's approximately 13.98M-row advertising dataset and implemented experiments with an XGBoost baseline and eight uplift models.
- Built a tested evaluation pipeline with row-alignment checks, validation-based model selection, Qini/AUUC, deciles, bootstrap intervals, and configurable targeting-policy analysis.
- Evaluated four aligned prediction artifacts on 629,082 rows. The validation-selected XGBoost conversion-probability ranking achieved final-partition normalized Qini **0.1735** (95% row-bootstrap interval **0.0905–0.2652**) and observed uplift **+0.7669 pp** at top 10%.
- Results are exploratory because the original holdout was inspected during development. Do not claim realized ROI, production deployment, reliable persuadable/do-not-disturb segments, or full 13.9M-row training without additional evidence and business assumptions.

## Tech stack

**Core evaluation:** Python, NumPy, pandas, PyArrow, scikit-learn, scikit-uplift, Matplotlib
**Original modeling experiments:** XGBoost, CausalML, EconML, PyTorch
**Application:** Streamlit
**Quality checks:** pytest, Ruff, notebook schema validation, Streamlit AppTest

## Author

**Anurag Jain**
M.Sc. Economics, Indira Gandhi Institute of Development Research (IGIDR), Mumbai

- Email: 25msceco021@igidr.ac.in
- LinkedIn: [Anurag Jain](https://www.linkedin.com/in/anurag-jain-6b831b255/)
- Kaggle: [anuragjaine](https://www.kaggle.com/anuragjaine)
- GitHub: [anuragjaine](https://github.com/anuragjaine)

## License

MIT — see [`LICENSE`](LICENSE).
