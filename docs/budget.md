# Frozen observation budgets

Run [cross-fitting](protocol.md#table-2-and-budget-scan) with `--budget-grid` and either `--protocol fixed` or `--protocol both`. Each node needs `raw_lengths.npy` so the exported predictions include `tokens`. From the repository root, pass the same nodes to the budget command and choose a new output directory.

```sh
python -m scripts.budget --nodes runs/node --predictions runs/readouts --out runs/budget
```

These paths follow the synthetic [offline example](../README.md#check-the-pipeline-offline). For the full study, use all 39 nodes and five outer folds. Each report includes `is_smoke` and counts of nodes, questions, prefixes and folds. The [archived-score example](../README.md#fit-and-evaluate-on-archived-scores) illustrates two widths only. The full scan requires four depths, generation lengths and pooled shrinkage.

For both PDF figures, install the [plotting dependencies](../requirements-plots.txt) and add `--plot`.

```sh
python -m scripts.budget --nodes runs/node --predictions runs/readouts --out runs/budget_with_plots --plot
```

## Comparisons

The scan holds the M and T fits from K = 10, H = 64 fixed across all 24 combinations of K ∈ {1, 2, 4, 5, 8, 10} and H ∈ {8, 16, 32, 64}. The [cross-fitting code](../trajuq/experiment.py) counts observation tokens by summing min(H, generated length) over the first K feature A branches. Hidden states stop at the pre-answer boundary. Costs exclude training, prefix construction and label generation.

Brier scores average individual label trials with equal total weight per question. The [bootstrap](../trajuq/scoring.py) draws 2,000 samples of original questions within tasks (seed 20260815). Each draw reuses the same question counts across models, prefixes, budgets and readouts.

- **Matched budgets.** At each (K, H), subtract M's Brier score from T's and compute a paired percentile interval. Summary means weight the 20 settings with K ≥ 2 equally. The relative reduction averages (M − T) / M over these settings.
- **Cross-budget comparisons.** Compare each T setting with M(10, 64). In each draw, subtract each observed contrast from its bootstrap value, divide by its bootstrap standard error and take the maximum absolute value across all 24 settings. The 95th percentile of these maxima gives the simultaneous interval multiplier (Appendix H.1). A constant contrast contributes zero and gets a zero-width interval. The report shows the 20 settings with K ≥ 2. Token ratios divide the setting's mean cost by the reference mean in each paired draw.
- **Subgroups.** Compare T(2, 64) with M(10, 64) by task and by model. Each group reuses the pooled question draws with weights restricted to that group. Intervals are descriptive and pointwise.

## Outputs

CSV files use unscaled Brier differences and fractions. Negative T-minus-M differences favor T. Columns ending in `_ci_low` and `_ci_high` give pointwise 95% percentile limits. Cross-budget Brier differences use `simultaneous_low` and `simultaneous_high`.

| File | Contents |
|---|---|
| `matched.csv` | Token costs, both Brier scores and paired differences for all 24 settings, with standard errors and intervals |
| `summary.csv` | Counts, equal-weight means for K ≥ 2, absolute and relative reductions, and the simultaneous multiplier |
| `cross_budget.csv` | T versus M(10, 64), simultaneous intervals, token ratios and savings for K ≥ 2 |
| `groups.csv` | Two versus ten branches at H = 64 by task and by model |
| `ceiling_ranges.csv` | Unweighted means by K × H ceiling range (Appendix F.1) |
| `allocation_pairs.csv` | First minus second for (5, 64) versus (10, 32) and (8, 64) versus (10, 64) (Appendix F.2) |
| `budget_route.pdf` | Optional plot of all 24 settings and four narrower H = 64 comparisons with M(10, 64). Lighter lines indicate smaller depths. |
| `observation_sensitivity.pdf` | Optional depth and width panels with pointwise intervals (Appendix E.2) |
