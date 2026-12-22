# Brier tables and paired comparisons

Run [cross-fitting](protocol.md) with `--protocol both` to obtain the nested and fixed readouts at K = 10, H = 64. From the repository root, use the same node directories and outer folds for all methods. Choose a new output directory.

```sh
python -m scripts.tables --nodes runs/node --predictions runs/readouts --baselines runs/cpu-baselines --out runs/tables
```

This [offline example](../README.md#check-the-pipeline-offline) uses synthetic observations and five CPU baselines. For the full comparison, supply all 39 nodes and five outer folds, then list the [CPU and semantic baseline directories](baselines.md#combining-the-outputs) together after `--baselines`. The [command](../scripts/tables.py) reports the methods supplied and lists omitted baselines in `tables.md`.

## Estimands

For a predicted failure probability q and C failures in n = 10 independent trials, the per-prefix Brier score is (q − C/n)² + (C/n)(1 − C/n). Average over models and prefixes within each question, then over questions in the task or pooled sample.

- **Table 1** compares nested M, U, M2, L and T. Each paired difference is T minus the control. The pooled T minus L comparison uses a 97.5% percentile interval. The other three use 95% intervals. Comparisons with M2 and U are post hoc.
- **Table 2** reports Brier scores and standard errors for fixed M, fixed T and the supplied baselines by task and overall. M and T use matched observations. Baselines differ in inputs and costs, so the additional fixed-reference contrasts are descriptive.

The [bootstrap](../trajuq/scoring.py) resamples original questions with replacement within each task 2,000 times (seed 20260815). Each draw uses the same question counts across models, prefixes and methods. Predictions stay fixed. The report computes paired differences within each draw, standard errors from the sample standard deviation across draws and intervals from bootstrap percentiles.

## Files

| Output | Units and scope |
|---|---|
| `tables.md` | Brier panels, nested contrasts, run scope and omitted baselines |
| `table1.csv` | Pooled nested estimates, standard errors and pointwise 95% intervals |
| `table2.csv` | Fixed-reference estimates, standard errors and pointwise 95% intervals by task and overall |
| `paired.csv` | T minus control and interval limits, all multiplied by 1,000, with `protocol`, `scope` and interval `level` |

Use [scripts.score](../scripts/score.py) for NLL and stratified AUROC. Brier and NLL use probabilities. AUROC uses each baseline's native ranking and each readout's final probability.
