# Appendix J experiments

Choose the Appendix J experiment to determine which inputs to prepare and when to refit. M denotes the learned mean, L the second-order readout and T the TrajUQ readout. K counts feature branches per prefix.

| Section | Inputs | Fitting and evaluation |
|---|---|---|
| [J.1 · MATH-500](appendix_math.md) | One pre-answer prefix per question and generator | Fit the probe and readouts per generator at K=10. Evaluate T at K=10 and K=2 with M fixed at K=10. |
| [J.2 · Process rewards](appendix_math.md#external-prm-outputs) | J.1 branches and process reward model (PRM) scores | Calibrate on training questions. Compare M and T at K=10 for each generator and scorer. |
| [J.3 · Kernels](#representation-and-outer-kernel) | All 39 QA nodes | Tune and refit each representation and outer kernel at K=2 and K=10. |
| [J.4 · Transfer](appendix_transfer.md) | Three Qwen2.5-7B-Instruct tasks | Fit on two tasks and apply the frozen pipeline to the third. |
| [J.5 · Predictors](#supervised-predictors) | Qwen2.5-72B-Instruct on StrategyQA | Search nine settings per predictor separately at K=2 and K=10. |
| [J.6 · Bandwidth](#bandwidth-search) | All 39 QA nodes | Retune M, L and T at K=10 on the original and expanded grids. |
| [J.7 · Online restart](appendix_online.md) | Live generation from task prompts | Fit scorers, readouts and restart thresholds on training questions. Count all generated tokens at evaluation. |

For MATH-500 collection or online generation, complete the matching [configuration template](../configs/appendix_j/README.md). For J.3–J.6, start with [QA nodes](#starting-from-qa-nodes).

## Starting from QA nodes

Run from the repository root with the [base dependencies](../requirements.txt) and completed [model collections](collection.md). The [study driver](pipeline.md#additional-qa-experiments) can schedule all four analyses. The commands below read `runs/study/nodes/<configuration stem>/<task>`. To specify individual directories, replace `--study-root runs/study/nodes` with `--nodes DIR ...`.

- **Node requirements.** Match the configured checkpoint and revision and use the strict pre-answer boundary. Each node needs 180 questions, 36 per outer test fold, with five positions per question and ten independent labels per prefix.
- **Collection identity.** Keep `unversioned` and `qa-b1-v1` nodes in separate runs. The strict boundary flag identifies the answer boundary only. Prefix placement depends on the collection protocol. Use distinct `collection_id` values or a matching set of legacy nodes without IDs. Identical settings can yield different samples.
- **Scope.** J.3 and J.6 pool 13 model configurations across three tasks. A smaller node list changes both tuning and evaluation and sets `scope` to `subset` in `run.json` and `summary.csv`. J.5 requires only the StrategyQA node specified above.

The [QA comparisons](../trajuq/appendix_qa.py) in J.3, J.5 and J.6 share probe scores, question folds, ordered feature A branches and independent labels across arms. At H=64, each branch supplies scores at depths 16 and 64. Readout training and evaluation both use the first K branches. Within each outer fold, [inner validation](protocol.md#fitting) gives each question equal total weight across the supplied nodes. Each arm shares its selected settings and shrinkage across nodes, then fits transforms and coefficients separately per node.

### Representation and outer kernel

```sh
python -m scripts.appendix_qa --experiment kernel --study-root runs/study/nodes --out runs/j3
```

L uses the two score variances and their covariance, each with denominator K. T embeds the empirical distribution U of centered score pairs. The outer kernel is Gaussian for `L` and `T` and linear for `L_linear` and `T_linear`.

The [readout](../trajuq/readout.py) fixes the mean-kernel formula across all four arms. For the standardized logit z of the endpoint mean, `k_mean(z, z′) = exp(−(z − z′)² / (2βm))`, where m is the median positive squared training distance. All arms use `k = k_mean × (1 + k_outer) / 2`.

Within each outer fold, the script selects β and the ridge penalty **separately for each arm and width** from nine combinations. The fitted mean bandwidth can therefore vary, including for linear arms. The [main budget scan](budget.md) keeps the ten-branch fit frozen.

Each node uses its own training medians. A Gaussian outer kernel uses the same β as the mean kernel. Within a fit, the Gaussian point kernel for U stays fixed at its training median for both T arms (multiplier 1). A linear outer kernel divides the inner product by the mean training self-inner-product, with a denominator floor of 10⁻¹².

Inspect `selected.csv` by `outer_fold`, `K` and `arm`. The columns `mean_beta`, `outer_beta` and `point_beta` give the squared-bandwidth multipliers. A blank indicates that the arm omits that Gaussian kernel.

### Supervised predictors

```sh
python -m scripts.appendix_qa --experiment supervised --study-root runs/study/nodes --out runs/j5
```

J.5 compares kernel ridge regression (L), a multilayer perceptron (MLP) and gradient-boosted decision trees (GBDT) on the endpoint mean, variances and covariance. T uses kernel ridge regression on the mean and distribution embedding. All four predictors share the inner validation questions. The code clips each candidate’s predictions to [0, 1] and selects its blend with the endpoint mean on those questions.

Each [candidate grid](../trajuq/readout.py) contains all nine parameter combinations.

| Predictor | First parameter | Second parameter |
|---|---|---|
| L and T | Squared-bandwidth multiplier 1, 0.5, 2 | Ridge penalty 0.01, 0.1, 0.001 |
| MLP | Hidden units 16, 32, 64 | L2 penalty 0.001, 0.01, 0.1 |
| GBDT | Maximum leaf nodes 7, 15, 31 | L2 regularization 0.1, 1, 10 |

MLP and GBDT use seed 0 and choose the first candidate in grid order on exact loss ties. L and T follow the main protocol’s tie rule.

### Bandwidth search

```sh
python -m scripts.appendix_qa --experiment bandwidth --study-root runs/study/nodes --out runs/j6
```

J.6 expands β from {0.5, 1, 2} to {0.5, 1, 2, 4, 8} with the same three ridge penalties. The two searches share inner validation predictions for the original nine candidates. Each search selects and refits its own winner. Compare the selected β values by outer fold.

## QA comparison outputs

Use a new output directory for each command. J.3, J.5 and J.6 write the files below. J.4 has a [separate transfer report](appendix_transfer.md#reports).

| File | Contents |
|---|---|
| `run.json` | Experiment, scope, node and collection IDs when available, collection protocol, folds and depths |
| `tuning.csv` | Candidate parameters, blend α, inner error and selection flag by fold, arm, search and K |
| `selected.csv` | Winning settings by fold, with `size` and `penalty` for MLP and GBDT or `beta` and `lam` for kernel fits |
| `predictions.csv` | Held-out probabilities by question, position, model, task and experiment. The `protocol` field identifies each refit. |
| `summary.csv` | Bernoulli Brier by experiment, arm, width and search, with `scope`, `collection_protocol` and counts of nodes, prefixes and questions |
| `COMPLETE` | Completion marker for all five folds and reports |

The summary averages independent-trial Brier losses within each question, then averages over questions. J.3, J.5 and J.6 report point estimates. The MATH-500 and transfer reports also include paired intervals.
