# Running the QA experiments

Run from the repository root with Python 3.12. The [pipeline driver](../scripts/pipeline.py) prints a command plan by default. Add `--execute` to run the stages in order. Each execution uses a new output directory, writes the argument lists to `commands.json` and creates `COMPLETE` only after every requested stage exits successfully. A failed stage stops the run. The individual commands remain available for resuming work.

## Choose a starting point

| Inputs | Options | Stages |
|---|---|---|
| No model weights | `--smoke` | Synthetic StrategyQA observations, both fitting protocols, five CPU baselines, tables, budgets and screening |
| Local Hugging Face cache | `--configs` and `--datasets` | Collect every listed checkpoint on every listed task, then fit and report |
| All study checkpoints and baseline dependencies | `--study --nli-model PATH` | Collect 13 × 3 nodes, pool selection across nodes and include all ten baselines |
| Collected nodes | `--nodes DIR ...` | Skip collection and fit on these nodes |
| Nodes and saved predictions | `--nodes DIR ... --readouts DIR` | Report from existing outputs without generation or fitting |

For collection, install [model dependencies](../requirements-models.txt) and cache the configured checkpoint revisions. The driver uses local files only. For semantic baselines install the [extra dependencies](../requirements-baselines.txt) and follow the [NLI and SRE-UQ setup](baselines.md#optional-semantic-methods). The `--device` option controls the NLI evaluator and defaults to CPU. The checkpoint configuration controls generation. The complete study plan is computationally expensive and creates local node directories including hidden states.

### Preview a model run

```sh
python -m scripts.pipeline --configs configs/Qwen2.5_7b.json --datasets strategyqa triviaqa --out runs/two_tasks
```

The driver automatically includes candidate selection when collecting TriviaQA. With existing nodes, request it explicitly using `--candidates`. A run on fewer nodes uses that subset for pooled tuning and calibration. [Question weights](protocol.md#question-weights-for-subsets) account for differences in model coverage across tasks.

### Preview the main study

```sh
python -m scripts.pipeline --study --nli-model /path/to/deberta --device cuda:0 --plot --out runs/study
```

Replace the model path before execution. For PDF figures, install `python -m pip install -r requirements-plots.txt` and keep `--plot`. For text and CSV reports alone, omit `--plot`. To distribute generation across machines, run the printed collection commands separately. Then pass all 39 completed nodes to a single pooled run so that tuning and calibration use the full training pool.

### Additional QA experiments

To include the four [Appendix J comparisons](appendix_j.md) that reuse the main QA collections, preview this plan.

```sh
python -m scripts.pipeline --study --appendix-qa --nli-model /path/to/deberta --device cuda:0 --out runs/study
```

The switch adds the kernel, transfer, supervised and bandwidth commands under `appendix_j/`. The individual commands also accept existing collection directories. These comparisons require their own fits and are separate from the reporting-only path. J.1, J.2 and J.7 use different model inputs or live generation. Run them separately using the [MATH-500](appendix_math.md) and [online](appendix_online.md) guides.

### Reuse existing outputs

The following command plans the reports for the [offline example](../README.md#check-the-pipeline-offline).

```sh
python -m scripts.pipeline --nodes runs/node --readouts runs/readouts --baselines runs/cpu-baselines --out runs/reports
```

With `--readouts`, the driver calls the reporting scripts. Supply the crossfit directory produced with `--protocol both --budget-grid` and the same collection directories. List each matching baseline directory once after `--baselines`. To use `--candidates`, supply a readout directory containing the TriviaQA export.

## Reports

| Stage | Paper | Files under the output directory |
|---|---|---|
| [Scoring](protocol.md#files-and-evaluation) | Appendix C.2 | `metrics.csv` with pooled and task-specific Brier, NLL and stratified AUROC |
| [Main tables](tables.md) | Tables 1 and 2 | `tables/tables.md`, two CSV panels and paired contrasts |
| [Observation budget](budget.md) | Sections 5.2, 5.3 and 5.5 | `budget/` with matched and cross-budget comparisons, subgroup summaries and optional plots |
| [Offline screening](screening.md) | Appendices G and H | `screening/` with coverage curves and paired differences |
| [Candidate selection](candidate_selection.md) | Section 5.6 and Appendix I | `selection/` with checkpoint choices, final failure rates and paired comparisons |

The main QA comparisons pool all five outer folds on 540 questions. Reports identify the selected subset and mark synthetic runs with `is_smoke`. For class shares and Brier contributions in C.3 and G.1, run [the outcome report](screening.md#outcome-composition) on nodes with parse counts.

## What the release contains

Choose a workflow by the inputs you have. The [paper](https://openreview.net/forum?id=jxNxRJIv0L) reports the original measurements. The commands above produce reports from your local runs.

| Goal | Inputs available here | Additional inputs |
|---|---|---|
| Inspect the kernels and compare frozen widths | [Core routines](../core/README.md) and [one StrategyQA fold](../README.md#fit-and-evaluate-on-archived-scores) of probe scores and counts | CPU dependencies |
| Run the main QA study and J.3–J.6 | QA questions, folds, branch order, checkpoint configurations and code | Matching checkpoint weights and compute, or compatible collected nodes. Full Table 2 also needs the [semantic baseline dependencies](baselines.md#optional-semantic-methods). |
| Run J.1 and J.2 | [MATH-500 templates](../configs/appendix_j/README.md), collection, calibration and readout code | Tokenized prefixes, folds, checkpoint and grader, or matching observations. J.2 takes [external PRM scores](appendix_math.md#external-prm-outputs). For an adapted Distributional PRM, supply the training procedure and weights separately. |
| Run J.7 | Online controller and local backend | Task prompts, question assignments, checkpoints, grading and [policy settings](appendix_online.md#settings) |

### Analysis coverage

The budget scripts cover the frozen scans in E.2. The score-position and probe-dimension refits (E.1 and E.3) and hardware timings (F.3) require separate experiments. For Appendix D, `scripts.score` reports AUROC point estimates and stratum coverage. AUROC standard errors and paired NLL and AUROC intervals require separate analysis.

### Original study materials

The submission supplement cited in the paper is a separate package of selected routines and aggregate results. The Appendix I path `results/triviaqa_selection_by_model.csv` belongs to that package. Use the [candidate selection command](candidate_selection.md) to generate a report from your own candidates.

Recomputing the published tables from the original runs requires the original per-record predictions, outcomes, observation costs and run settings. These files and the submission supplement are outside this repository. New runs store observations and predictions locally and regenerate the question bootstrap draws using Appendix C.2.
