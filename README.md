# TrajUQ

**Predicting LLM Reasoning Failure under Limited Observation Budgets** · [ICLR 2027 · OpenReview](https://openreview.net/forum?id=jxNxRJIv0L)

Yulu Wang · Ziqian Zeng · Zhifeng Tang · Kan Chen

[Video overview](media/TrajUQ.mp4) (59 seconds, English narration and captions) · [Download MP4](https://github.com/Yulu-Wang-ZJU/TrajUQ/raw/refs/heads/main/media/TrajUQ.mp4)

TrajUQ estimates the probability that a model will answer incorrectly when it continues from a given reasoning prefix under a fixed decoding policy. A probe scores short branches sampled from the prefix. TrajUQ combines the mean endpoint score with the distribution of branch scores centered at each observed depth. This lets it distinguish sets of branches that have the same endpoint mean but different patterns of disagreement.

In the paper’s post-hoc budget comparison (§5.3), two-branch TrajUQ used **about 80% fewer observation tokens** per prefix and achieved a lower Brier score than the learned endpoint-mean readout (M) with ten branches. Both readouts used frozen fits and a 64-token observation horizon.

| Readout | Mean observation tokens per prefix | Brier score (lower is better) |
|---|---:|---:|
| TrajUQ, 2 branches | 90.10 | 0.1966 |
| Learned endpoint-mean readout (M), 10 branches | 450.5 | 0.2011 |

The [observation budget](docs/budget.md#comparisons) counts up to 64 generated tokens per branch in this comparison. The probe reads hidden states only before the [final-answer marker](docs/collection.md#answer-boundaries). Prefix construction, label generation, fitting and wall-clock time are separate costs.

Try the [CPU example](#fit-and-evaluate-on-archived-scores) with the supplied scores and outcome counts. For new observations, use a model that exposes hidden states. Train the probe on the observed branches’ outcomes and the risk readout on a separate set of labeled continuations from the same prefixes.

[Quick start](#quick-start) · [QA pipeline](#qa-pipeline) · [Experiment guide](docs/pipeline.md) · [Appendix J](docs/appendix_j.md) · [Citation](#citation)

## What is included

This repository provides the TrajUQ implementation, a single-fold CPU example and tools for new experiments. The [experiment guide](docs/pipeline.md#what-the-release-contains) lists the inputs and coverage for each analysis.

The QA pipeline pairs [540 questions and their folds](dataset/README.md) with [13 checkpoint configurations](configs/) across three tasks. It collects observations, fits probes and readouts by question fold, and produces these reports.

| Analysis | Entry point | Paper |
|---|---|---|
| [Nested and fixed-reference Brier comparisons](docs/tables.md) | `scripts.tables` | Tables 1 and 2 |
| [Frozen observation budgets](docs/budget.md) | `scripts.budget` | Sections 5.2, 5.3 and 5.5 |
| [Offline screening](docs/screening.md) and [outcome breakdown](docs/screening.md#outcome-composition) | `scripts.screen` | Appendices C.3, G and H |
| [TriviaQA answer selection](docs/candidate_selection.md) | `scripts.select_candidates` | Section 5.6 and Appendix I |

For the pooled QA study, collect all 39 model–task pairs or supply matching local nodes. The [budget guide](docs/budget.md) also covers the frozen width and depth scans in Appendix E.2.

## Quick start

Use Python 3.12 and run the commands from the repository root. The quick start and offline pipeline run on CPU without model downloads.

```sh
python -m venv .venv
```

Activate the environment with `source .venv/bin/activate` on macOS or Linux, or `.\.venv\Scripts\Activate.ps1` in Windows PowerShell.

```sh
python -m pip install -r requirements.txt
python core/example.py
```

The [kernel example](core/README.md) uses three synthetic inputs. The first two share the same endpoint mean. Compare the first two rows of the mean and joint kernel matrices to see which kernel distinguishes these inputs. This example stops before fitting a readout.

### Fit and evaluate on archived scores

The [Qwen2.5-7B / StrategyQA example](examples/) uses outer fold 0. It fits the learned endpoint-mean readout (`M`) and TrajUQ (`T`) on 144 questions and evaluates them on 36 held-out questions. The input files contain probe scores at two depths for ten branches per prefix, plus separate outcome counts.

**Train with ten branches, then query with two.** Run the commands below with a fresh output filename.

```sh
python -m scripts.train_readout --frozen --out runs/frozen.csv
python -m scripts.evaluate --predictions runs/frozen.csv
```

Each readout is fitted once on all ten training branches. The same coefficients, training transforms and bandwidths serve both queries. The two-branch query uses only the first two held-out slots to compute its endpoint mean and centered distribution.

The CSV has one row per held-out prefix (36 questions × 5 positions), `fit_branches=10`, and four risks named `M_k10`, `M_k2`, `T_k10` and `T_k2`. The evaluator loads test outcomes separately and prints Brier and stratified AUROC for each column. Its final line compares T at two branches with M at ten. A negative paired Brier difference favors T.

This single-fold example uses β = 1, λ = 0.01 and α = 1. The [paper’s budget scan](docs/budget.md) estimates α from pooled training-side predictions and freezes it across all 24 query budgets.

**Refit at a single width.** Use `--branches` to train fresh readouts and evaluate them at the same width.

```sh
python -m scripts.train_readout --branches 2 --out runs/risk2.csv
python -m scripts.evaluate --predictions runs/risk2.csv
python -m scripts.train_readout --branches 10 --out runs/risk10.csv
python -m scripts.evaluate --predictions runs/risk10.csv
```

## QA pipeline

Each node represents one checkpoint on one task. For custom subsets, [pooled tuning and scoring](docs/protocol.md#question-weights-for-subsets) give each original question equal total weight across its models and prefixes.

The [pipeline driver](scripts/pipeline.py) previews commands by default. This example plans a run for one checkpoint and two tasks.

```sh
python -m scripts.pipeline --configs configs/Qwen2.5_7b.json --datasets strategyqa triviaqa --out runs/two_tasks
```

Add `--execute` to run a plan. The [experiment guide](docs/pipeline.md) covers the 39-node study, local model dependencies, existing nodes and reports from saved predictions. With `--nodes` and `--readouts` together, the driver skips collection and fitting. Install [plotting dependencies](requirements-plots.txt) and add `--plot` for PDF figures.

### Check the pipeline offline

Run the synthetic example to generate tables, budget summaries and screening reports on CPU.

```sh
python -m scripts.pipeline --smoke --out runs/offline --execute
```

To run the stages individually, use the paths below. The collector generates synthetic responses, hidden states and token costs for 25 StrategyQA question IDs. The metrics file identifies these runs with `is_smoke=True`.

```sh
python -m scripts.collect --config configs/Qwen2.5_7b.json --dataset strategyqa --smoke --out runs/node
python -m scripts.crossfit --nodes runs/node --out runs/readouts --budget-grid
python -m scripts.baselines --nodes runs/node --out runs/cpu-baselines
python -m scripts.score --nodes runs/node --predictions runs/readouts runs/cpu-baselines --bootstrap --out runs/metrics.csv
```

The standalone scoring command above pools all five outer folds into 58 rows. Five rows cover the nested readouts, 48 cover M and T at 24 budgets with frozen fits, and five cover the CPU baselines. The driver also requests task-specific rows with `--by-task`. Use fresh output paths for new experiments. Run the unit tests with `python -m unittest discover -s tests -v`.

### Collect from a language model

Install PyTorch for your device and place the configured checkpoint in your local Hugging Face cache.

**Answer boundaries.** Each full node has 180 anchors and 9,000 feature A branches. Each must contain exactly one literal `Final Answer:` marker after a nonempty reasoning segment. Collection stops at the first violation. Resuming with the same seed can reproduce the same output. Follow the [diagnostic and resume instructions](docs/collection.md#answer-boundaries) and use strict-mode nodes for comparisons.

```sh
python -m pip install -r requirements-models.txt
python -m scripts.collect --config configs/Qwen2.5_7b.json --dataset strategyqa --local-files-only --out runs/qwen7_strategyqa
```

After collection, repeat the `crossfit`, `baselines` and `score` commands in the [offline example](#check-the-pipeline-offline) with `runs/qwen7_strategyqa` in place of `runs/node`. Choose new output paths for each stage.

For pooled selection and calibration, pass all 39 completed model–task directories together after `--nodes` in each command. Use the same [collection protocol](docs/protocol.md#inputs) throughout. For TriviaQA, add `--candidates` to `scripts.crossfit` to export candidate scores during held-out prediction.

The [reporting commands](docs/pipeline.md#reports) use completed cross-fitting outputs. Table 1 uses nested selection. Table 2 and the observation-budget scan use the fixed reference fit. See [what the examples cover](docs/protocol.md#verification-scope).

| Task | Reference |
|---|---|
| Inspect the mean, centered branch vectors and kernel equations | [Core routines](core/README.md) · [Readout implementation](trajuq/readout.py) |
| Configure checkpoints, answer boundaries and hidden states | [Collection guide](docs/collection.md) |
| Fit probes, select readouts and evaluate budgets | [Cross-fitting and evaluation](docs/protocol.md) |
| Run the remaining semantic baselines | [Extra models and dependencies](docs/baselines.md) |

## Additional experiments

The [Appendix J guide](docs/appendix_j.md) maps each experiment to its inputs, fitting procedure and outputs. For MATH-500 collection and online restarting, copy a [JSON template](configs/appendix_j/README.md) to a local settings directory and fill in the paths and experiment settings.

| Experiment | Entry point | Paper |
|---|---|---|
| [MATH-500 observations and frozen-width comparison](docs/appendix_math.md) | `scripts.appendix_collect_math`, `scripts.appendix_math` | J.1 |
| [Scalar and distributional process rewards](docs/appendix_math.md#external-prm-outputs) | `scripts.appendix_math` | J.2 |
| [Representation and outer kernel](docs/appendix_j.md#representation-and-outer-kernel) | `scripts.appendix_qa --experiment kernel` | J.3 |
| [Transfer to a held-out task](docs/appendix_transfer.md) | `scripts.appendix_transfer` | J.4 |
| [Supervised predictors](docs/appendix_j.md#supervised-predictors) | `scripts.appendix_qa --experiment supervised` | J.5 |
| [Bandwidth search](docs/appendix_j.md#bandwidth-search) | `scripts.appendix_qa --experiment bandwidth` | J.6 |
| [Online stopping and restarting](docs/appendix_online.md) | `scripts.appendix_online` | J.7 |

Add `--appendix-qa` to the [study plan](docs/pipeline.md#preview-the-main-study) to run J.3–J.6 on the QA nodes. J.3 and J.5 fit each width separately. J.1 queries a ten-branch fit with two branches. J.2 uses external PRM scores. J.7 counts all generated tokens, including abandoned attempts and auxiliary branches.

## Citation

```bibtex
@inproceedings{wang2027trajuq,
  title     = {{TrajUQ}: Predicting {LLM} Reasoning Failure under Limited Observation Budgets},
  author    = {Wang, Yulu and Zeng, Ziqian and Tang, Zhifeng and Chen, Kan},
  booktitle = {International Conference on Learning Representations},
  year      = {2027},
  url       = {https://openreview.net/forum?id=jxNxRJIv0L}
}
```

## License

We release the TrajUQ code under the [MIT License](LICENSE). The benchmark questions and reference answers retain their [upstream licenses and attribution](dataset/LICENSES.md).
