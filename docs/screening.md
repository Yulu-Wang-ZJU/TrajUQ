# Offline prefix screening

Offline screening ranks prefixes by predicted failure risk and keeps the same fraction of trial weight in each model, task and prefix position. It uses out-of-fold predictions and independent continuation outcomes with the generation policy and fitted models held fixed. For final answers, see [candidate selection](candidate_selection.md).

## Run

Use the node directories and the completed `scripts.crossfit` output from the [QA pipeline](../README.md#qa-pipeline). Run from the repository root. The default comparison needs `--protocol both --budget-grid` during cross-fitting.

```sh
python -m scripts.screen --nodes runs/node --predictions runs/readouts --out runs/screening
```

For a PDF of the coverage curves, install Matplotlib 3.6 or later and append `--plot` to the command. Use a fresh output directory each time. The CSV output requires only the base dependencies.

The example uses the synthetic node from the offline pipeline. Its results carry `is_smoke=True`. For the pooled study, pass all 39 model–task directories together after `--nodes` and supply predictions from the corresponding joint cross-fitting run across all five outer folds.

| Screening option | Readers and observation budgets | Paper |
|---|---|---|
| `--protocol fixed` | T(2,64) and M(10,64) from the frozen budget grid | Low-budget offline screening, Appendix H |
| `--protocol nested` | T, M and M2, each at (10,64) with nested tuning | Equal-coverage screening, Appendix G |
| `--protocol both` | Both comparisons reported separately | Default |

The first number in each budget is branch count K and the second is observation horizon H in tokens. M uses the endpoint mean, M2 uses the means at two depths and T uses the endpoint mean and centered branch distribution.

## Selection and uncertainty

1. Give each original question unit weight across its models and prefixes. Multiply each record’s weight by its number of independent label trials to obtain trial mass.
2. Within each model–task–prefix-position stratum, rank records from lowest to highest predicted failure risk. Pool outer folds within that stratum. Retain 20% through 100% of the trial mass in ten-percentage-point steps. At a boundary tie, every record with the tied score receives the same fractional inclusion, determined solely by the remaining trial mass and the total mass of the tied group.
3. Sum selected weighted failure counts over strata and divide by selected trial mass. At full coverage all readers retain the same outcomes.
4. Use the [question bootstrap](../trajuq/scoring.py) from Appendix C. Draw original questions within tasks 2,000 times with seed 20260815. Each question has one multiplicity per draw across readers, models and prefix positions. Recompute the selection boundary with those multiplicities, keeping the predictions fixed. Compute each contrast within the same draw before taking the 2.5th and 97.5th percentiles.

## Outputs

- `screening_rates.csv` gives the retained failure rate and its pointwise interval in percent for each protocol, reader and coverage.
- `screening_contrasts.csv` gives T minus M and, for nested tuning, T minus M2 in percentage points. A negative difference indicates lower retained failure for T.
- `screening.pdf` is optional. Shaded bands show descriptive pointwise 95% intervals. The dotted line marks the 50% comparison.

Both tables mark 50% coverage with `focus_50` and record the number of questions, prefix records, strata and model–task pairs. Both the nested and fixed-reference screening analyses are post hoc. In Appendix G, the authors specified T versus M at 50% coverage as the primary comparison before computing the results. T versus M2 is descriptive. Each interval applies to one coverage level.

## Outcome composition

Add `--outcomes` to a nested or combined screening run to produce the class shares in Appendix C.3 and the Brier breakdown in G.1.

```sh
python -m scripts.screen --nodes runs/node --predictions runs/readouts --protocol nested --outcomes --out runs/outcomes
```

This report requires `unparsed_count` in every node’s `labels.csv`. New collections record a missing normalized answer as an extraction failure. Format compliance is independent of extraction. For example, a terminal-line fallback can recover a correct answer. Resuming an older collection preserves its original columns. For nodes with only aggregate failures, run the coverage analysis without `--outcomes`.

`outcome_composition.csv` partitions independent trials into three classes.

| Class | Count per prefix | Failure target |
|---|---|---:|
| `unparsed` | `unparsed_count` | 1 |
| `parsed_incorrect` | `failures - unparsed_count` | 1 |
| `correct` | `count - failures` | 0 |

The report uses the nested M and T predictions at (10,64) before screening. `trials` is the raw class count. `share_pct` uses question weights. Each conditional Brier score divides the class’s weighted loss by its own trial weight and is blank for an empty class. Each `contribution_x1000` divides that class’s weighted T minus M loss by the weight of **all** trials and multiplies by 1,000. The three contributions sum to 1,000 times the pooled Brier difference. Share and contribution intervals use the same 2,000 paired question draws.
