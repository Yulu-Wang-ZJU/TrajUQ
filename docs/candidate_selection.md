# Offline answer selection on TriviaQA

The post-hoc analysis in [Appendix I](https://openreview.net/forum?id=jxNxRJIv0L) selects one saved answer for each model and question. Every pool contains ten completed feature A answers from the 25% anchor prefix (`P025`), including pools where all answers agree. For decisions about which prefixes to retain, see [prefix screening](screening.md).

## Run

Start from a [collected TriviaQA node](collection.md#model-collection). Run from the repository root with new output directories.

```sh
python -m scripts.crossfit --nodes runs/qwen7_triviaqa --protocol fixed --candidates --out runs/trivia_readouts
python -m scripts.select_candidates --candidates runs/trivia_readouts/candidates.csv --out runs/selection
```

The first command tunes on the supplied nodes. For pooled training, pass all 39 model–task directories after `--nodes` and keep all five outer folds. Candidate export requires `--protocol fixed` or `--protocol both` and at least one real TriviaQA node. Only TriviaQA contributes candidates, covering 180 questions across 13 models in the full study.

If you already have `candidates.csv`, run just the second command. It reads the saved scores and outcomes directly. To plot the final failure rates, install the [plotting dependencies](../requirements-plots.txt) and append `--plot` to that command.

## Candidate scores

Each question uses its held-out outer fold. At depths h = 8, 16, 32 and 64, the short-branch methods rescore all ten candidates using states capped at the last available pre-answer token. The lowest score wins, with ties going to the smallest numeric branch ID. The final choice uses h = 64.

| Method | Decision rule |
|---|---|
| Single answer | Use the mean of the ten binary failures as the expected failure rate of a uniform draw. |
| Current-prefix Probe | Apply the separately trained prefix classifier to each candidate state. |
| GUARD-style selection | Choose once by minimum mean token entropy over the full continuation, including the answer. |
| Branch probe | Rank by the candidate's branch failure score p at depth h. |
| TrajUQ | Rank by the frozen fixed-reference readout F(p, U), including the shrinkage fitted on training questions. |

TrajUQ replaces the endpoint mean with the candidate's p. All ten candidates share U, the distribution of score pairs at min(16, h) and h centered across branches. The selector uses the recorded correctness of the chosen branch for evaluation.

GUARD requires `mean_token_entropy` for every P025 feature A response. The collector computes this mean in nats from the full token distributions after generation processing. The saved NLL covers only the sampled tokens. If any entropy is missing, cross-fitting omits GUARD from the entire export.

## CSV inputs and outputs

Include one row per candidate and checkpoint in `candidates.csv`. Each model must cover the same questions, and each question must use the same outer fold across models.

| Columns | Required values |
|---|---|
| `model`, `question`, `dataset`, `position`, `outer_fold` | Model and question IDs, `triviaqa`, `P025` and a fold from 0 to 4 |
| `branch_id`, `H` | The same ten distinct numeric IDs from 0 to 19 at each of the four depths |
| `failure`, `probe`, `trajuq` | Binary failure and two scores in [0, 1] |
| Optional `current`, `entropy`, `answer` | Prefix score in [0, 1], nonnegative mean token entropy and normalized answer text (possibly empty) |

Keep each branch's failure, answer and full-continuation entropy fixed across checkpoints.

| Output | Contents |
|---|---|
| `choices.csv` | Chosen branch, score, available answer and failure by method and checkpoint. `final` marks reported choices. GUARD uses `full`. |
| `pool_failures.csv` | Final failures by model and question, including the uniform baseline as a fraction |
| `triviaqa_selection.csv` | Failure rates in percent, differences from Single answer and paired intervals in percentage points |
| `triviaqa_selection_by_model.csv` | Per-model failure rates and differences from Single answer |
| `contrasts.csv` | Method minus reference, including TrajUQ versus Branch probe and GUARD when available. `models_lower` counts models with strictly lower failure for the first method. |
| `run.json` | Scope, methods and resampling settings |
| `triviaqa_selection.pdf` | Optional plot of final failure rates |

The analysis averages models within each question, then weights questions equally. The implementation uses the package's [question bootstrap](../trajuq/scoring.py) with seed 20260815 and 2,000 draws with replacement, shared across methods. The paired 95% percentile intervals are descriptive and unadjusted for task or observation choices.
