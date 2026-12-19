# Reports and artifact storage

## Verified real-data evaluation

The corrected four-file artifact set completed an **exploratory evaluation on 629,082 rows**. The verified final report is available at:

**[Google Drive — Criteo evaluation report ZIP](https://drive.google.com/file/d/1iP_1RJaJPqz2FvL0SS1WhS9PZcAlpcbt/view?usp=drivesdk)**

- **Size:** 645,578 bytes
- **Entries:** 20
- **SHA256:** `5be69f0b54866783e35b715d88b858cd55fee435b165c45e0ab116f89ad7bcd1`
- **Contents:** small metrics/policy/deciles/curves reports, strict-JSON metadata, input-validation evidence, baseline classification metrics, and figures
- **Not included:** the large combined prediction Parquet or raw dataset

The downloaded Drive bytes matched the local SHA256 and passed the archive CRC check. Full model results and input hashes are summarized in the [root README](../README.md#3-verified-exploratory-real-data-evaluation).

## Curated GitHub ROI publication

The separate [illustrative ROI report](../docs/illustrative-roi-scenarios.md) contains explicit INR assumptions, formulas, base-case and sensitivity results, intervals, sources, and limitations. Its machine-readable files are:

- [`docs/illustrative-roi-scenarios.csv`](../docs/illustrative-roi-scenarios.csv)
- [`docs/illustrative-roi-scenarios.json`](../docs/illustrative-roi-scenarios.json)

These three curated ROI files are tracked in Git under `docs/`; they are **not embedded in the Drive evaluation ZIP** and are not realized business results.

## Local generated outputs

`reports/generated/` is created by Notebook 07 or the evaluation CLI and is ignored by Git. It contains metrics, strict-JSON metadata, combined predictions, policies, audit evidence, and figures from the supplied input files. Preserve its validation-then-evaluation Parquet row order for tied-score read-back.

To regenerate the reports, follow the [Kaggle runbook](../docs/kaggle-runbook.md) or the [root README quickstart](../README.md#6-quickstart). Do not manually edit generated evidence to imply new business assumptions or a fresh confirmatory run.

## Synthetic outputs

Any files under `reports/demo/` are synthetic software-test outputs. They are ignored by Git, must not be cited as Criteo results, and must not be used in a resume or business presentation.

## Evidence limitations

The supplied holdout was already inspected during model development. Generated reports therefore remain exploratory even when validation, hashes, read-back, and archive integrity checks pass. Confirmation requires a fresh untouched holdout, fresh end-to-end run, external sample, or prospective experiment. Actual monetary ROI additionally requires genuine cost, conversion-value, currency, and budget inputs.
