# Cross-fitting and evaluation

## Inputs

Use one [completed node](collection.md#resuming-and-matching-collections) per checkpoint and task. For model comparisons, use strict nodes with a common collection protocol. Keep synthetic checks and unversioned collections in separate runs.

The source key in `dataset/questions.jsonl` fixes each question's outer fold and inner groups across models, prefixes and branches. A full node has 180 questions. Each outer fold reserves 36 for evaluation and divides the other 144 into five inner groups. The 110/35/35 groups in `dataset/collection_splits.csv` serve collection only.

Each prefix has ten feature A branches in [slot order](../trajuq/collection/branch_ids.csv), ten other feature B branches for completed-response baselines and ten independent label continuations. Let C denote the number of independent failures and n the number of label trials.

## Fitting

For each node and outer fold, [cross-fitting](../trajuq/crossfit.py) trains 16 branch probes on outer-training questions. The exclusions determine which probe supplies each input.

| Probe fits | Excluded inner groups | Use |
|---|---|---|
| 1 | None | Score the outer test questions. |
| 5 | One group h | Score h for inner validation. Combine the five held-out groups to train the final readout. |
| 10 | Each pair j and h | Score training group j while validating the readout on h. |

Each probe fits logistic regression to standardized depth-64 feature A states after whitened PCA with 32 components. Each branch weighs 1/650. Gemma3-4B excludes coordinate 443. Each probe reuses its transform and coefficients across depths. Inner probes score depths 16 and 64. The outer probe scores 8, 16, 32 and 64.

The [readout](../trajuq/readout.py) fits kernel ridge regression to C/n with an unpenalized intercept and normalized weights proportional to n/65. It takes an array of shape `(records, branches, 2)` with the earlier score first and endpoint score second. At H = 64, use depths 16 and 64. The [core routines](../core/README.md) take endpoint scores and distribution coordinates separately.

| Readout | Inputs |
|---|---|
| M | Endpoint mean O |
| U | Empirical distribution of score pairs centered across branches at each depth |
| M2 | O and the depth-16 mean |
| L | O, the two variances and their covariance, each moment normalized by 1/K |
| T | O and the full centered distribution U |

M2, L and T use the [joint kernel](../core/README.md) `0.5 × K_O × (1 + K_U)`. K_O compares endpoint means. M2 and L replace T's distribution kernel K_U with a Gaussian kernel on their additional inputs.

### Question weights for subsets

For each outer fold, [selection](../trajuq/experiment.py) pools inner validation predictions across the supplied nodes. If an original question contributes m records across models and prefixes, each record gets weight 1/m. Pooled baseline calibration, shared tuning in the Appendix J QA comparisons and held-out scoring use the same rule. Each task's total weight follows its question count.

In the full study, 13 models × 5 prefixes give each record weight 1/65. With two StrategyQA models and one TriviaQA model, the weights are 1/10 and 1/5 respectively. Tasks with equal question counts still contribute equally. The node-specific probe and regression weights stay fixed as described above.

The manifests for the main readouts, baselines and Appendix J.3, J.5 and J.6 record `pool_weighting=equal_question_v1`.

### Nested readouts for Table 1

Use `--protocol nested` for all five readouts at K = 10, H = 64. For each readout and outer fold, select one setting and shrinkage coefficient across the supplied nodes. Each node refits its own transforms and regression coefficients.

1. Evaluate all nine combinations of squared-bandwidth multiplier β ∈ {1, 0.5, 2} and ridge penalty λ ∈ {0.01, 0.1, 0.001}.
2. For each combination, fit α ∈ [0, 1] by weighted least squares on pooled inner validation predictions. For M, M2, L and T, predict (1 − α)O + αq, where q is the regression output clipped to [0, 1]. U replaces O with the weighted training failure rate.
3. Minimize the question-weighted squared error against C/n. For candidates within 10⁻¹² of the minimum, prefer the reference pair (1, 0.01), then larger λ, then β closest to one in log space, then smaller β.

### Table 2 and budget scan

Use `--protocol fixed` for M and T with β = 1 and λ = 0.01. Each readout and outer fold still gets its own fitted α. The default `--protocol both` shares inner predictions across protocols. For [Table 2](baselines.md), use fixed M and T at K = 10, H = 64.

Add `--budget-grid` to query the same fixed-reference fits at 24 settings. K ranges over 1, 2, 4, 5, 8 and 10 branches. H ranges over 8, 16, 32 and 64 tokens. Each query takes the first K feature A slots and scores depths min(16, H) and H, capped at the available pre-answer tokens. The coordinates coincide at H = 8 and H = 16. The [budget report](budget.md) counts min(generated length, H) per branch and summarizes the 20 multi-branch settings separately.

## Files and evaluation

Keep each `predictions.csv` with its original manifest. The [reporting commands](pipeline.md#reports) accept completed directories or their prediction files. Supply the same nodes and folds used for fitting.

| File | Purpose |
|---|---|
| `run.json` | Readout scope, protocols, folds and [collection IDs](collection.md#resuming-and-matching-collections) |
| `tuning.csv` | Grid points, α, validation errors and which settings each protocol uses |
| `predictions.csv` | Held-out probabilities by model, task, question, position, outer fold and method |
| `COMPLETE` | Confirms that cross-fitting finished all requested folds |
| `selection.json` | Baseline scope, folds, collection IDs and calibration choices |

Reports match node and fold coverage, collection protocol, smoke flags, `run_id` and `collection_id` before joining predictions to independent outcomes. Each method must cover the same records. Main readout rows must declare `protocol`, `arm`, `K` and `H`. Only named Table 2 baselines with a `selection.json` manifest and native rankings can inherit the comparison keys. Use the [Appendix J reports](appendix_j.md) for width-specific refits.

[Run scoring](../scripts/score.py) with `--by-task` to add task rows and `--bootstrap` for standard errors and pointwise 95% percentile intervals on losses and available token counts. The [bootstrap](../trajuq/scoring.py) uses 2,000 question resamples within tasks and seed 20260815.

- **Brier** averages squared error over the ten individual binary outcomes per prefix.
- **NLL** clips probabilities to [10⁻¹², 1 − 10⁻¹²].
- **Stratified AUROC** ranks readouts by final probability and baselines by their native ranking fields. Within each model, task and prefix position, ties get half credit. Strata with both outcomes enter the average in proportion to their weighted trial mass. Check `eligible_strata`, `total_strata` and `eligible_trial_fraction` for coverage.

Use [scripts.tables](tables.md) for paired Brier comparisons and [scripts.budget](budget.md) for simultaneous cross-budget intervals.

## Offline decisions

[Prefix screening](screening.md) ranks held-out prefix risks within each model, task and position. It reselects the retained mass in every bootstrap draw and evaluates it with independent counts from `labels.csv`.

[Answer selection](candidate_selection.md) ranks ten saved TriviaQA answers at P025. Add `--candidates` to a fixed or combined fit to export `candidates.csv`. Each branch contributes its own endpoint and shares the pool's centered distribution. Recorded branch outcomes evaluate the choices.

## Verification scope

- The [single-fold example](../README.md#fit-and-evaluate-on-archived-scores) starts from saved probe scores and uses α = 1. `--frozen` queries ten-branch fits at widths ten and two. `--branches` refits at one width. `scripts.train_readout` fits M and T with training labels. `scripts.evaluate` uses held-out labels for Brier and stratified AUROC.
- The [cross-fitting test](../tests/test_crossfit.py) removes synthetic outer test outcomes and flips held-out branch labels. It checks that predictions and tuning stay identical.
- The [offline pipeline](../README.md#check-the-pipeline-offline) checks collection, cross-fitting, [CPU baselines](baselines.md#data-and-verification), scoring, Brier tables, budgets and screening on one synthetic node. Use model observations for semantic baselines and TriviaQA selection. The full pooled study uses all 39 model–task pairs.
