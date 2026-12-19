# Illustrative Criteo ROI scenarios — assumptions, not measured business results

[← Project README](../README.md) · [Methodology](methodology.md) · [Kaggle runbook](kaggle-runbook.md) · [Artifact guide](../reports/README.md)

> **Warning:** These are research-informed planning assumptions chosen for scenario analysis. They are **not user-verified business inputs, measured Criteo economics, or realized campaign ROI**. The underlying holdout was already inspected, so all results remain exploratory.

## Research basis and chosen assumptions

Public benchmarks are directional and vary by audience, objective, category, and season:

- Nico Digital's 2026 planning table gives an India ecommerce/D2C CPM band of **₹120–₹240 per 1,000 impressions**, within a much wider cross-industry range. It explicitly describes these as planning bands, not quotes.[1](https://www.nicodigital.com/performance-marketing/meta-ads-cost-in-india-cpm-cpc-benchmarks/)
- Superads reports substantial Indian CPM volatility in its anonymized dataset of over **US$3B** in Facebook ad spend.[1](https://www.superads.ai/facebook-ads-costs/cpm-cost-per-mille/india)
- Admitad analysis covering more than **3 million orders** reports AOV rising from **US$32 to US$35**.[1](https://www.medianews4u.com/indias-online-shopping-market-sees-16-growth-in-orders-and-18-rise-in-gmv-in-first-five-months-of-2026-admitad/)
- Nykaa's official FY26 presentation reports **45.1% gross margin, 20.2% contribution margin, and 7.5% EBITDA margin** on a consolidated basis.[2](https://www.nykaa.com/media/wysiwyg/uiTools/2026-5/Investor-Presentation-Q4-2026.pdf)

**Channel and margin caveats:** the CPM sources are Facebook/Meta benchmarks, **not Criteo auction quotes**. CPM alone cannot determine cost per targeted user; impressions per user must also be assumed. Nykaa's reported contribution margin is contextual only and is **not** used as the pre-ad margin because its presentation cost stack includes fulfillment and selling/marketing lines. Subtracting this campaign's ad cost from an after-marketing margin could double-count marketing.

For illustration only, a rounded planning FX of **₹90/US$** converts US$35 to about ₹3,150, rounded down to **₹3,000 AOV**. This FX is not a current market quote. Admitad's broad online-shopping AOV is not this dataset's net revenue per order, so applying a margin directly to it is a simplifying assumption. Contribution margins of **10%, 20%, and 30% before this incremental campaign's ad cost but after order-variable non-ad costs** are scenario assumptions, not measured margins for this project. Actual value must use the business's own net revenue, product costs, returns, fulfillment, payment fees, and repeat-purchase economics.

| Scenario | CPM | Impressions per targeted user | Cost per targeted user | Assumed AOV | Pre-campaign contribution margin | Value per incremental conversion | Budget |
|---|---:|---:|---:|---:|---:|---:|---:|
| Conservative | ₹240 | 20 | **₹4.80** | ₹3,000 | 10% | **₹300** | ₹100,000 |
| Base | ₹180 | 10 | **₹1.80** | ₹3,000 | 20% | **₹600** | ₹100,000 |
| Optimistic | ₹120 | 5 | **₹0.60** | ₹3,000 | 30% | **₹900** | ₹100,000 |

The **₹100,000 budget is an arbitrary common planning cap**, not a research benchmark. Currency is **INR** in every scenario.

## Formulas

```text
cost per targeted user       = CPM / 1,000 × impressions per targeted user
value per conversion         = AOV × pre-campaign contribution margin
ad cost                      = targeted users × cost per targeted user
incremental value            = incremental conversions × value per conversion
net incremental value        = incremental value − ad cost
net ROI (%)                  = 100 × net incremental value / ad cost
break-even uplift (pp)       = 100 × cost per targeted user / value per conversion
```

This is **net ROI**, not ROAS. A budget caps targeted users at `floor(budget / cost_per_target)`.

## Scenario results

Results use the validation-selected `xgboost_classifier` score on the **314,541-row final evaluation partition**. Intervals are 95% row-bootstrap intervals from 100 replicates with seed 44. XGBoost is a correlational conversion-probability ranking, not a causal uplift estimate.

| Scenario | Requested | Evaluated after budget | Users | Uplift | Net incremental value | Net ROI (95% interval) |
|---|---:|---:|---:|---:|---:|---:|
| Conservative | 10% | 6.62% | 20,833 | +1.0410 pp | **−₹34,934.40** | **−34.93%** [−76.70%, +3.07%] |
| Conservative | 20% | 6.62% | 20,833 | +1.0410 pp | **−₹34,934.40** | **−34.93%** [−76.70%, +3.07%] |
| Base | 10% | 10.00% | 31,454 | +0.7669 pp | **+₹88,118.04** | **+155.64%** [−15.67%, +305.62%] |
| Base | 20% | 17.66% | 55,555 | +0.5372 pp | **+₹79,058.17** | **+79.06%** [−12.10%, +159.26%] |
| Optimistic | 10% | 10.00% | 31,454 | +0.7669 pp | **+₹198,230.46** | **+1,050.37%** [+279.48%, +1,725.28%] |
| Optimistic | 20% | 20.00% | 62,908 | +0.4756 pp | **+₹231,545.85** | **+613.45%** [+275.82%, +937.28%] |

### Base-case detail

- **Top 10%:** ad cost **₹56,617.20**; incremental value **₹144,735.24**; net value **₹88,118.04**; net ROI **155.64%**. Break-even uplift is **0.30 pp**, versus observed **0.7669 pp**.
- **Requested top 20%:** the budget caps targeting at **55,555 users (17.66%)**, not 62,908. Ad cost is **₹99,999.00**; incremental value is **₹179,057.17**; net value is **₹79,058.17**; net ROI is **79.06%**. Observed uplift after the cap is **0.5372 pp**.

## Interpretation

- The **base-case point estimates are positive**, but both 95% intervals cross zero. They do **not** establish reliable profitability.
- The **conservative case is loss-making at the point estimate**; its interval also crosses zero.
- The **optimistic case is highly positive by construction** and must not be used as a forecast.
- Budget caps materially change the evaluated audience and uplift, so requested and evaluated fractions must be reported together. In the conservative case, both requested fractions collapse to the same 20,833-user capped policy.
- The intervals resample holdout rows only. They **do not include uncertainty** in CPM, impressions per user, AOV, margin, FX, or budget.
- These scenarios exclude any unmodeled creative, technology, agency, or implementation costs and do not establish incrementality beyond the exploratory treatment/control contrast.
- Replace every assumption with actual business values and evaluate a fresh untouched holdout or prospective experiment before making deployment or investment decisions.

## Provenance and downloadable files

These scenarios derive from the [final exploratory evaluation report ZIP](https://drive.google.com/file/d/1iP_1RJaJPqz2FvL0SS1WhS9PZcAlpcbt/view?usp=drivesdk), whose verified SHA256 is `5be69f0b54866783e35b715d88b858cd55fee435b165c45e0ab116f89ad7bcd1`. The ZIP contains the evaluation metadata and input hashes. See the [root README](../README.md#3-verified-exploratory-real-data-evaluation) for the complete model comparison and selected-model intervals. This GitHub publication adds only the small ROI report and scenario tables; it does not add prediction Parquet files, retrain models, or represent a fresh confirmatory run.

- [Machine-readable assumptions and sources (JSON)](illustrative-roi-scenarios.json)
- [Full point estimates and intervals (CSV)](illustrative-roi-scenarios.csv)
