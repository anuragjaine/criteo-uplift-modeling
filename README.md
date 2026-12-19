# Criteo Uplift Modeling

**Causal machine-learning experiments with a validated, reproducible evaluation and targeting-policy pipeline.**

[![Python](https://img.shields.io/badge/Python-3.11%2B-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-experimental-red.svg)](https://pytorch.org/)
[![EconML](https://img.shields.io/badge/EconML-experimental-purple.svg)](https://econml.azurewebsites.net/)
[![CausalML](https://img.shields.io/badge/CausalML-experimental-black.svg)](https://github.com/uber/causalml)
[![Status](https://img.shields.io/badge/Status-Exploratory%20real--data%20run-yellow.svg)](#3-verified-exploratory-real-data-evaluation)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

> **Current status:** the corrected four-file artifact set passed row-alignment validation and completed an **exploratory real-data evaluation on 629,082 rows**. The evaluation package, Notebooks 07–08, tests, and Streamlit policy simulator are implemented. [Illustrative INR ROI scenarios](docs/illustrative-roi-scenarios.md) are published with explicit assumptions; they are **not measured business economics or realized ROI**. Actual business ROI and confirmatory validation on a fresh untouched holdout or prospective experiment remain pending.

## Quick links

| Artifact | Link | What it contains |
|---|---|---|
| Final exploratory evaluation | [Google Drive report ZIP](https://drive.google.com/file/d/1iP_1RJaJPqz2FvL0SS1WhS9PZcAlpcbt/view?usp=drivesdk) | Verified metrics, deciles, policies, curves, metadata, input-validation evidence, and figures |
| Illustrative ROI report | [`docs/illustrative-roi-scenarios.md`](docs/illustrative-roi-scenarios.md) | Research-informed INR assumptions, formulas, base case, sensitivities, intervals, and limitations |
| ROI scenario data | [CSV](docs/illustrative-roi-scenarios.csv) · [JSON](docs/illustrative-roi-scenarios.json) | Machine-readable assumptions and full point/interval outputs |
| Corrected baseline notebook | [`notebooks/03-baseline-correlational-ml-corrected.ipynb`](notebooks/03-baseline-correlational-ml-corrected.ipynb) | Corrected cells 4 and 11; the original notebook remains preserved separately |
| Methodology | [`docs/methodology.md`](docs/methodology.md) | Metrics, causal assumptions, reproducibility, and review of Notebooks 02–06 |
| Kaggle runbook | [`docs/kaggle-runbook.md`](docs/kaggle-runbook.md) | Input requirements, verified settings, execution, and result-sharing instructions |

The verified Drive report ZIP is **645,578 bytes**, contains **20 entries**, and has SHA256:

`5be69f0b54866783e35b715d88b858cd55fee435b165c45e0ab116f89ad7bcd1`. It contains small reports and figures, not the large combined prediction Parquet. The separate GitHub ROI publication is not embedded in that ZIP.

## 1. Project question and scope

Standard conversion modeling predicts **who will convert**. Uplift modeling asks a different question:

> **Which users convert because of the ad?**

The original analysis uses Criteo's anonymized uplift dataset and a saved sample of **2,096,938 rows** from approximately 13.98M rows. The saved EDA reports an 85/15 treatment/control split and a 0.292% conversion rate. These rare outcomes make ranking validation and uncertainty analysis essential.

Notebooks 01–06 contain the original experiments. Notebooks 07–08 and the `criteo_uplift` package provide the reusable evaluation and business-policy workflow. **No full 13.98M-row retraining, production deployment, or live scoring service is claimed.**

## 2. Implemented vs. pending

| Component | Status |
|---|---|
| Original EDA, XGBoost baseline, meta-learners, EconML models, and DragonNet | Experimental outputs in Notebooks 01–06; interpretations require the methodology review |
| Corrected four-file schema and row-alignment validation | Implemented and verified on the corrected 629,082-row artifact set |
| Validation/final-evaluation split and validation-based model selection | Implemented and tested |
| Qini, normalized AUUC, raw areas, uplift@10%/20%, and deciles | Implemented; cross-checked against `scikit-uplift`, including tied scores |
| Selected-model row-bootstrap intervals | Implemented; 100/100 real-data replicates succeeded |
| Optional cost/value/budget policy simulation | Implemented and tested; real business inputs remain user-controlled |
| Notebook 07 evaluation and Notebook 08 business scenarios | Implemented; exploratory real-data outputs generated and read back locally |
| Illustrative INR ROI scenarios | [Published with explicit assumptions](docs/illustrative-roi-scenarios.md); not actual business results |
| Reusable package, CLI, configuration, input hashes, and strict JSON | Implemented |
| Streamlit targeting-policy dashboard | Implemented; synthetic demo and real generated-file rendering verified |
| Real monetary ROI | **Not established**; actual cost, conversion value, currency, and budget remain unverified |
| Confirmatory causal validation | **Pending** a fresh untouched holdout, fresh end-to-end run, external sample, or prospective experiment |
| Live scoring of new users in Streamlit | Not implemented; the app evaluates saved holdout predictions |

## 3. Verified exploratory real-data evaluation

### 3.1 Input validation and split integrity

The corrected baseline from `results (4).zip` matches the meta-learner, EconML, and DragonNet files exactly on treatment and outcome at every supplied row. The original misaligned baseline was rejected and preserved separately; it was not used.

- **Source archive:** `results (4).zip`
- **Archive SHA256:** `0a7a8fcb83383a2c8eea8834d6a7f740341cefad4ea691fb7997b10402be167b`
- **Supplied rows:** 629,082
- **Training indices:** 1,467,856 unique rows
- **Test indices:** 629,082 unique rows
- **Index check:** training and test indices are disjoint and jointly cover exactly `0..2,096,937`
- **Joint treatment/outcome counts:** `(0,0)=94,179`, `(0,1)=183`, `(1,0)=533,068`, `(1,1)=1,652`
- **Rejected baseline SHA256:** `3a03c577ca5821136224f857ef5e72e3a3314bdf3d959f037d3d231c688ef4de`

<details>
<summary><strong>Verified prediction-file SHA256 hashes</strong></summary>

| File | SHA256 |
|---|---|
| `baseline_predictions.parquet` | `e97ed79348f0614de503aae8edfda4923d8573aeaf44b30fe2ad0893f7a8df7f` |
| `meta_learner_predictions.parquet` | `f3c775b4490cec2da2a1de90b5fd4096071e7c78a7f0904b3509784f1d3546fd` |
| `econml_predictions.parquet` | `66712baa6a9c59bdccfa1a35022cbc6a6b95ec538952e88dcd639eb3e87a984d` |
| `dragonnet_predictions.parquet` | `ef973ae24f0ea108fd68e344a04fd50996e4f357f0802fef19de3c3dec8e3000` |

</details>

Row-order equality is a validated alignment check, **not proof of user-level identity**, because the artifacts lack a shared user identifier. Future training should save a stable `row_id` with every prediction artifact.

### 3.2 Evaluation design

- **Validation rows:** 314,541
- **Final-evaluation rows:** 314,541
- **Split:** joint treatment/outcome-stratified, validation fraction 0.5, seed 42
- **Selection rule:** maximum validation Qini, then AUUC, then model name
- **Selected score:** `xgboost_classifier`
- **Uncertainty:** 100 row-bootstrap replicates on the final partition; 100 succeeded and 0 skipped
- **Bootstrap seed:** 44 (`random_state + 2`), aligned between the evaluation pipeline and Notebook 08
- **Reported policies:** top 10% and top 20%; 1,000 curve points

**Important:** XGBoost is a correlational conversion-probability ranking, not a causal uplift estimate. The supplied holdout was already inspected during model development, so splitting it now does not create a pristine confirmatory test.

### 3.3 All-model final-partition results

Validation rank comes from the separate validation partition; the metric columns below are final-partition results.

| Validation rank | Model | Normalized Qini | Normalized AUUC | Uplift@10% (pp) | Uplift@20% (pp) |
|---:|---|---:|---:|---:|---:|
| 1 | `xgboost_classifier` | 0.173545 | 0.005644 | 0.7669 | 0.4756 |
| 2 | `dragonnet` | 0.134963 | 0.004366 | 0.7447 | 0.4188 |
| 3 | `causal_forest_dml` | 0.014090 | 0.000445 | 0.4515 | 0.2616 |
| 4 | `linear_dml` | 0.081364 | 0.002627 | 0.4937 | 0.3397 |
| 5 | `x_learner` | 0.090990 | 0.002935 | 0.7411 | 0.3961 |
| 6 | `r_learner` | 0.080112 | 0.002567 | 0.6094 | 0.3274 |
| 7 | `causal_forest` | 0.044358 | 0.001428 | 0.4931 | 0.3131 |
| 8 | `t_learner` | 0.065541 | 0.002118 | 0.6089 | 0.3367 |
| 9 | `s_learner` | 0.037691 | 0.001218 | 0.4241 | 0.2155 |
| 10 | `random` | 0.027983 | 0.000912 | 0.0896 | 0.0803 |

The final-partition treatment/control difference is **0.113953 pp** across these rows. It is not, by itself, proof of causality or a model-selection criterion.

### 3.4 Selected-model estimates and intervals

| Metric | Estimate | 95% row-bootstrap interval |
|---|---:|---:|
| Normalized Qini | 0.173545 | [0.090548, 0.265196] |
| Normalized AUUC | 0.005644 | [0.003026, 0.008361] |
| Treatment/control difference | +0.113953 pp | [+0.074444, +0.159025] pp |
| Uplift at top 10% | +0.766915 pp | [+0.252988, +1.216856] pp |
| Uplift at top 20% | +0.475634 pp | [+0.250547, +0.691517] pp |
| Incremental conversions at top 10% | 241.225 | [79.575, 382.750] |
| Incremental conversions at top 20% | 299.212 | [157.614, 435.019] |

Top 10% contains **31,454 users**; top 20% contains **62,908 users**. These are observed exploratory holdout policy estimates, not realized campaign results. Normalized metrics can be unstable when perfect-model denominators are near zero; inspect raw areas, curves, decile counts, and intervals alongside them.

## 4. Illustrative monetary ROI scenarios

The pipeline does not invent missing business inputs. Separately, a clearly labeled planning analysis publishes three **assumption-driven INR scenarios**:

| Scenario | Cost/target | Value/incremental conversion | Budget | Net ROI at top 10% | Net ROI for requested top 20% |
|---|---:|---:|---:|---:|---:|
| Conservative | ₹4.80 | ₹300 | ₹100,000 | −34.93% | −34.93%; capped to 6.62% |
| Base | ₹1.80 | ₹600 | ₹100,000 | +155.64% | +79.06%; capped to 17.66% |
| Optimistic | ₹0.60 | ₹900 | ₹100,000 | +1,050.37% | +613.45% |

The base-case point estimates are positive, but their 95% bootstrap intervals cross zero. The conservative case is loss-making at its point estimate, and the optimistic case is positive largely by construction. Budget caps change the evaluated audience, so requested and evaluated fractions must be reported together.

See the **[full ROI assumptions, formulas, intervals, sources, and limitations](docs/illustrative-roi-scenarios.md)**. These scenarios are not pipeline defaults, observed monetization, causal proof, or a forecast.

## 5. Reproducibility and verification

The verified run preserves the following behavior:

1. Validate all four files before combining them; never merge predictions by row position without treatment/outcome checks.
2. Preserve validation-split order followed by evaluation-split order in `evaluation_predictions.parquet`.
3. Use stable ranking because substantial score ties can change top-k and decile membership when row order changes.
4. Record input SHA256 hashes, split metadata, software versions, bootstrap counts, and seeds in strict JSON.
5. Align Notebook 08 and pipeline business bootstraps at seed 44 so unchanged assumptions reproduce point estimates and intervals.
6. Read back saved metrics, deciles, policies, and curves rather than relying only on in-memory results.

Local verification completed with **34 passing tests**, Ruff, strict-JSON checks, input-hash checks, all-model saved-file read-back, and Streamlit AppTest rendering. GitHub CI runs Ruff and pytest on Python 3.11 and 3.12 through [`.github/workflows/ci.yml`](.github/workflows/ci.yml).

## 6. Quickstart

### 6.1 Install and test

Use **Python 3.11 or newer**; current Streamlit releases do not support Python 3.10.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[dev]'
pytest
ruff check src tests scripts streamlit_app
```

`requirements.txt`, `requirements-dev.txt`, and `requirements-training.txt` provide alternative installation entry points. `requirements-lock.txt` records the local environment. Evaluating existing predictions does not require the heavy training stack.

### 6.2 Run a synthetic end-to-end demo

```bash
make demo
```

This writes ignored files under `reports/demo/`. **Synthetic outputs are software tests, not Criteo results, and must not be cited as project findings.**

### 6.3 Open the dashboard

```bash
streamlit run streamlit_app/app.py --server.address 0.0.0.0 --server.port 8501
```

The default source is a clearly labeled synthetic demo. To analyze real outputs, choose **Local generated file** after Notebook 07 or upload the generated `evaluation_predictions.parquet`.

### 6.4 Run the real evaluation

Place these files in `data/predictions/`:

- `baseline_predictions.parquet`
- `meta_learner_predictions.parquet`
- `econml_predictions.parquet`
- `dragonnet_predictions.parquet`

Use the corrected baseline, not the rejected original. The verified settings, with paths shown explicitly, are:

```bash
python scripts/run_evaluation.py \
  --prediction-dir data/predictions \
  --output-dir reports/generated \
  --validation-fraction 0.5 \
  --bootstrap-samples 100 \
  --confidence-level 0.95 \
  --seed 42 \
  --top-fractions 0.1 0.2 \
  --curve-points 1000
```

The same settings are available in [`configs/evaluation.yaml`](configs/evaluation.yaml), so this also works:

```bash
python scripts/run_evaluation.py --config configs/evaluation.yaml
```

The loader stops safely if files are missing, schemas are invalid, row counts differ, scores are invalid, or treatment/outcome values are not aligned row by row. See the **[Kaggle runbook](docs/kaggle-runbook.md)** for dataset setup and notebook execution.

### 6.5 Add genuine business assumptions

Edit the `business` section of `configs/evaluation.yaml` or rerun Notebook 08 with:

- cost per targeted user;
- value per incremental conversion;
- currency;
- optional total budget.

If cost and conversion value are missing, the pipeline reports incremental outcomes and leaves monetary ROI blank. The published INR scenarios are a separate illustration and are not automatically loaded as real configuration.

## 7. Evaluation and metric definitions

1. Validate and combine the four prediction files.
2. Split the supplied rows into joint treatment/outcome-stratified validation and final-evaluation partitions.
3. Compare every model on validation and select by Qini, then AUUC, then model name for deterministic ties.
4. Report all models on the final partition and flag the validation-selected model.
5. Bootstrap rows on the final partition for the selected model and report percentile intervals.
6. Save deciles, policy curves, strict-JSON metadata, input hashes, software versions, and figures.

Key definitions:

- `qini_coefficient`: normalized Qini area above the random diagonal divided by the perfect-model area above that diagonal.
- `auuc`: the analogous **normalized** area under the uplift curve; it is not raw AUUC.
- `qini_area` and `uplift_area`: raw per-user areas for auditability.
- `uplift_at_k`: treatment conversion rate minus control conversion rate among the overall highest-scored top-k users.
- `incremental_conversions`: top-k count multiplied by that observed rate difference.
- `net ROI`: `(incremental value − ad cost) / ad cost`, not ROAS.

See **[`docs/methodology.md`](docs/methodology.md)** for formulas, causal assumptions, bootstrap details, tied-score handling, and ROI definitions.

## 8. Generated outputs and storage

Notebook 07 / the CLI writes to `reports/generated/` locally or `/kaggle/working/evaluation` on Kaggle:

```text
validation_metrics.csv
evaluation_metrics.csv
selected_model_metrics.csv
selected_model_summary.json
baseline_classification_metrics.parquet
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

Generated reports, prediction artifacts, archives, and local Drive downloads are ignored by Git. The curated [ROI report](docs/illustrative-roi-scenarios.md) and its small CSV/JSON tables are tracked separately under `docs/`. See [`reports/README.md`](reports/README.md) for artifact-storage details.

## 9. Repository structure

```text
criteo-uplift-modeling/
├── configs/                 # Local and Kaggle YAML configuration
├── docs/
│   ├── methodology.md       # Metrics, assumptions, and review of notebooks 02–06
│   ├── kaggle-runbook.md    # Real-data execution instructions
│   ├── illustrative-roi-scenarios.md
│   ├── illustrative-roi-scenarios.csv
│   └── illustrative-roi-scenarios.json
├── notebooks/
│   ├── 01–06                # Original experimental notebooks
│   ├── 03-baseline-correlational-ml-corrected.ipynb
│   ├── 07-evaluation-qini-auuc.ipynb
│   └── 08-business-strategy-and-roi.ipynb
├── reports/
│   ├── README.md            # Artifact and storage guide
│   └── generated/           # Ignored local real-data outputs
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

## 10. Methodology corrections and limitations

The original experiments remain useful, but these interpretations must not be presented as validated findings:

- Significant KS tests on 2.1M rows do not by themselves prove confounding.
- A raw treatment/control difference is not automatically non-causal; its meaning depends on the assignment mechanism.
- ATE similarity to the naive difference is not a model-selection criterion.
- Some bottom-decile groups labeled “Do-Not-Disturb” have positive observed uplift in the saved outputs.
- Predicted uplift sign and per-user CATE intervals do not prove individual customer behavior.
- Random subsampling described as stratified should be corrected in future training code.
- Saved package versions/hardware and the original documentation do not fully match.
- Row alignment without a stable user identifier remains an assumption.
- Bootstrap intervals quantify row-sampling variability, not all causal, model, economic, or deployment uncertainty.

**Confirmation requires a new untouched holdout or a fresh end-to-end run with preprocessing fitted only on training data, validation-based tuning, and one final evaluation. An external sample or prospective A/B test would provide stronger evidence.**

## 11. Resume-ready project wording

**Criteo Uplift Modeling — Causal Machine Learning _(Exploratory Evaluation and Illustrative ROI Complete; Confirmatory Validation Pending)_**

`Python · Pandas · XGBoost · CausalML · EconML · PyTorch · Streamlit`

- Created a 2.10M-row sample from Criteo's approximately 13.98M-row advertising dataset and implemented experiments with an XGBoost baseline and eight uplift models.
- Built a tested evaluation pipeline with four-file alignment checks, validation-based model selection, Qini/AUUC, deciles, bootstrap intervals, input hashes, and configurable targeting-policy analysis.
- Validated the corrected artifacts on 629,082 rows. The validation-selected XGBoost conversion-probability ranking achieved final-partition normalized Qini **0.1735** (95% row-bootstrap interval **0.0905–0.2652**) and observed uplift **+0.7669 pp** at top 10%.
- Published explicit illustrative INR cost/value/budget scenarios with formulas and sensitivity intervals. Base-case point estimates are positive but intervals cross zero; these are not realized business economics.
- Results remain exploratory because the original holdout was inspected during development. Do not claim realized ROI, production deployment, reliable persuadable/do-not-disturb segments, confirmatory causal proof, or full 13.9M-row training. Confirmation requires a fresh untouched holdout or prospective experiment and genuine business inputs.

## Tech stack

- **Core evaluation:** Python, NumPy, pandas, PyArrow, scikit-learn, scikit-uplift, Matplotlib
- **Original modeling experiments:** XGBoost, CausalML, EconML, PyTorch
- **Application:** Streamlit
- **Quality checks:** pytest, Ruff, notebook schema validation, Streamlit AppTest

## Author

**Anurag Jain**

M.Sc. Economics, Indira Gandhi Institute of Development Research (IGIDR), Mumbai

- Email: 25msceco021@igidr.ac.in
- LinkedIn: [Anurag Jain](https://www.linkedin.com/in/anurag-jain-6b831b255/)
- Kaggle: [anuragjaine](https://www.kaggle.com/anuragjaine)
- GitHub: [anuragjaine](https://github.com/anuragjaine)

## License

MIT — see [`LICENSE`](LICENSE).
