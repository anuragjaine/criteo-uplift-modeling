# Methodology and identification notes

## Research question

Which users have the largest incremental conversion response to being eligible for an advertiser's ad auction? The target is a ranking policy for an experiment-like population, not a claim that a model can reveal each user's unobserved counterfactual.

## Treatment definition and estimand

Criteo's field guide defines treatment as whether an advertiser participates in the real-time-bidding (RTB) auction for a user. Exposure indicates whether the advertiser wins the auction and the user is actually shown an ad. The primary estimand here is the intent-to-treat (ITT) effect of treatment assignment:

ITT = E[Y | T=1] - E[Y | T=0]

The use of assignment maintains the randomized comparison. Exposure is post-assignment and can be affected by auction competition and user characteristics. A causal effect of actual exposure is a different estimand and should not be obtained by simply replacing treatment with exposure in the current workflow.

## Dataset construction caveat

The public v2.1 file pools several incrementality tests. The public file does not expose campaign IDs or campaign-specific assignment probabilities. The evaluation code uses the observed pooled treatment share as the assignment propensity for inverse-propensity-weighted cumulative gain. This is transparent and reproducible, but it is an approximation for a pooled benchmark. A campaign-level analysis would require the campaign identifier and the randomization probability for each campaign.

## Uplift ranking and Qini

Let p denote the pooled treatment assignment probability. For each held-out observation i, define the inverse-propensity-weighted incremental outcome:

g_i = Y_i [T_i / p - (1 - T_i) / (1 - p)]

Sort observations by the model's predicted uplift score, descending. The cumulative sum of g_i is the estimated incremental gain from targeting each successive prefix. The random policy reference is the straight line between zero and the full-population endpoint.

AUUC is the area under the cumulative gain curve. The Qini coefficient used in this repository is the area between the model's cumulative gain curve and the random policy line. The implementation returns the full curve so the metric can be inspected, not treated as a black-box number.

The conversion-propensity baseline is a useful non-causal ranking comparison, but its score estimates conversion propensity rather than treatment effect.

## Subgroup uplift

At a target fraction k, the workflow takes the top-ranked k share of the held-out data and estimates:

mean(Y | T=1, selected) - mean(Y | T=0, selected)

The code also reports a normal-approximation interval for a difference in two independent Bernoulli proportions. With rare conversion outcomes, this interval can be approximate or unstable in small subgroups. Always show event counts and consider a bootstrap or exact interval before drawing high-stakes conclusions.

## Business translation

The scenario calculator estimates incremental conversions by multiplying the observed subgroup ITT conversion gap by the number selected. It then applies analyst-supplied contribution margin and average advertising cost per selected user. These inputs do not come from the Criteo dataset. The resulting net contribution and ROI are scenarios, not realized or independently verified financial outcomes.

## What the analysis can and cannot say

Can say:
- which scoring model produced the strongest Qini/AUUC ranking on the provided holdout;
- how treatment-control conversion differences vary across score-ranked subgroups;
- how economics change under explicit margin and cost assumptions.

Cannot say from this data alone:
- the true treatment effect for an individual user;
- which anonymized feature corresponds to a real-world customer attribute;
- campaign-specific effects without campaign identifiers;
- the financial return of an actual advertiser campaign without cost and margin data;
- that a low-score segment is harmed by ads unless the observed effect and uncertainty support that claim.

Model selection on one holdout can overfit the holdout ranking. Confirm the selected approach on another untouched holdout or prospective randomized campaign before deployment.

## Primary sources

- Criteo AI Lab, Criteo Uplift Prediction Dataset: https://ailab.criteo.com/criteo-uplift-prediction-dataset/
- Diemert, E., Betlei, A., Renaudin, C., & Amini, M. (2018), A Large Scale Benchmark for Uplift Modeling, AdKDD Workshop, KDD.
- Künzel, S. R., Sekhon, J. S., Bickel, P. J., & Yu, B. (2019), Metalearners for estimating heterogeneous treatment effects using machine learning, PNAS.
