# Criteo Uplift Modeling

**Causal machine learning experiments for incremental advertising impact, now with a reproducible evaluation and targeting-policy pipeline.**

[![Python](https://img.shields.io/badge/Python-3.11%2B-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-experimental-red.svg)](https://pytorch.org/)
[![EconML](https://img.shields.io/badge/EconML-experimental-purple.svg)](https://econml.azurewebsites.net/)
[![CausalML](https://img.shields.io/badge/CausalML-experimental-black.svg)](https://github.com/uber/causalml)
[![Status](https://img.shields.io/badge/Status-Real--data%20evaluation%20pending-orange.svg)]()
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

> **Current status:** notebooks 01–06 contain original modeling experiments. The new evaluation package, Notebooks 07–08, tests, and Streamlit policy simulator are implemented and synthetic-tested. **Real Criteo evaluation metrics are not stored in this checkout** because the supplied release archives could not be downloaded in the sandbox. Run `docs/kaggle-runbook.md` to generate them from the original artifacts.

## Project question

Standard conversion modeling predicts **who will convert**. Uplift modeling asks a different question:

> **Which users convert because of the ad?**

The original analysis uses Criteo's anonymized uplift dataset and a saved sample of **2,096,938 rows** from approximately 13.98M rows. In that sample, the saved EDA reports an 85/15 treatment/control split and a 0.292% conversion rate. These rare outcomes make ranking validation and uncertainty analysis essential.

## Implemented vs. pending

| Component | Status |
|---|---|
| Original EDA, XGBoost baseline, meta-learners, EconML models, DragonNet notebooks | Experimental outputs in notebooks 01–06 |
| Four-file schema and row-alignment validation | Implemented and tested |
| Validation/final holdout split and validation-based model selection | Implemented and tested |
| Qini, normalized AUUC, raw areas, uplift@10%/20%, deciles | Implemented; cross-checked against `scikit-uplift` |
| Selected-model row-bootstrap intervals | Implemented and tested |
| Optional cost/value/budget policy simulation | Implemented and tested; no assumptions are invented |
| Notebook 07 evaluation and Notebook 08 business scenarios | Implemented; no saved real-data outputs yet |
| Reusable `src/criteo_uplift` package, CLI, configuration, file hashes | Implemented |
| Streamlit targeting-policy dashboard | Implemented; includes a clearly labeled synthetic demo |
| Real Criteo Qini/AUUC/ROI results | **Pending a successful run with the original artifacts** |
| Live scoring of new users in Streamlit | Not implemented; the app evaluates saved holdout predictions |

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

`requirements.txt`, `requirements-dev.txt`, and `requirements-training.txt` provide alternative installation entry points. `requirements-lock.txt` records the exact versions used for the synthetic test run. Evaluating existing predictions does not require the heavy training stack.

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
6. Save deciles, policy curves, strict-JSON metadata, input hashes, software versions, and figures.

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
evaluation_predictions.parquet
run_metadata.json
summary.md
figures/
```

Generated reports and local prediction artifacts are ignored by Git.

## Repository structure

```text
criteo-uplift-modeling/
├── configs/                 # Local and Kaggle YAML configuration
├── docs/
│   ├── methodology.md       # Metrics, assumptions, and review of notebooks 02–06
│   └── kaggle-runbook.md    # Real-data execution instructions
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

## Resume wording while real evaluation is pending

**Criteo Uplift Modeling — Causal Machine Learning _(In Progress)_**
`Python · Pandas · XGBoost · CausalML · EconML · PyTorch · Streamlit`

- Created a 2.10M-row sample from Criteo's approximately 13.98M-row advertising dataset and implemented experiments with an XGBoost baseline and eight uplift models.
- Built a tested evaluation pipeline with row-alignment checks, validation-based model selection, Qini/AUUC, deciles, bootstrap intervals, and configurable targeting-policy analysis.
- Real-data model comparison and ROI conclusions are pending execution with the original Kaggle artifacts.

After a successful real run, replace the final bullet with the actual validation design, selected model, metrics, baseline, and interval—not an unsupported ROI claim.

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
