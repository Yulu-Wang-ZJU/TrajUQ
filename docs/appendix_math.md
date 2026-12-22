# MATH-500 readouts and process reward models

Appendix J.1 and J.2 use one pre-answer prefix per MATH-500 question. Fit the probe, readouts and shrinkage separately for each generator. J.1 compares branch budgets. J.2 compares scorers on the same branches.

## Commands

Run the [readout command](../scripts/appendix_math.py) from the repository root with the [base dependencies](../requirements.txt). Supply one or both generator directories and a new output directory. The first command uses the probe alone. The second adds scalar and distributional process reward models (PRMs).

```sh
python -m scripts.appendix_math --inputs runs/math_qwen runs/math_gemma --protocol fixed --out runs/math_probe
python -m scripts.appendix_math --inputs runs/math_qwen runs/math_gemma --protocol fixed --scorers probe scalar condot --calibration temperature --out runs/math_prm
```

Use the same protocol for both comparisons. `--protocol fixed` sets β=1 and λ=0.01. `--protocol nested` searches nine [training-side candidates](protocol.md#nested-readouts-for-table-1). Both estimate shrinkage on training folds. Include `probe` once in `--scorers`. When adding `scalar` or `condot`, select `--calibration temperature` or `--calibration platt`.

## Collecting local observations

If you already have the [generator inputs](#generator-inputs), skip collection. Otherwise, copy the [Qwen](../configs/appendix_j/collect_math_qwen.json) or [Gemma](../configs/appendix_j/collect_math_gemma.json) template, complete the [required settings](../configs/appendix_j/README.md#offline-collection-for-j1-and-j2) and run the [collector](../scripts/appendix_collect_math.py) once per generator. For later PRM scoring, [save the observations](#retaining-the-same-observations-for-later-prm-scoring) during collection.

```sh
python -m scripts.appendix_collect_math --config /path/to/collect_math_qwen.json --prefixes /path/to/qwen-prefixes.jsonl --out runs/math_qwen
python -m scripts.appendix_collect_math --config /path/to/collect_math_gemma.json --prefixes /path/to/gemma-prefixes.jsonl --out runs/math_gemma
```

Set `model` to a generator ID below, `seed` to an integer, and `max_new_tokens` and `label_draws` to positive integers. Configure the [backend](online_backend.md#backend-configuration) for that generator.

Supply 500 JSONL records with the same question IDs across generators. Tokenize each file with its generator’s tokenizer.

| Fields | Required values |
|---|---|
| `question`, `reference_answer` | Unique nonempty string ID and the reference for the math grader |
| `prompt_ids`, `prefix_ids` | Nonempty token arrays for the prompt and the generated reasoning prefix, respectively. Stop the prefix before the answer marker. |
| `outer_fold` | Integer test fold ID. Use all five IDs from 0 to 4. |
| `inner0` through `inner4` | In each column, use −1 for the corresponding test fold and all five IDs 0–4 across the training questions. For example, `inner2` is −1 wherever `outer_fold` is 2. |

Before loading the generator, the collector checks the question IDs, presence of references, token arrays, outer fold IDs and all five inner assignments. It samples ten ordered feature branches per prefix and draws label continuations from a separate random stream. The grader receives each full attempt, including the reasoning prefix. The local backend requires exactly one answer marker and a nonempty reasoning segment before it on every feature branch. Collection stops if a branch lacks a usable state.

The default backend is [LocalGenerator](../trajuq/online_backend.py). To supply a different loader, pass `--backend module:factory`. The factory receives `("math500", backend_settings)` and returns an object with `decode(ids)`, `generate(context, limit, seed)`, `observable(prefix, branch, horizon)`, `states(context, observed_tokens, depths)` and `correct(question_record, generated_ids)`. Locate the answer boundary on the full continuation before capping observations at 64 tokens. Exclude tokens crossing the boundary even when the marker ends after token 64. Return two state vectors in depth order, 16 then 64.

For a PRM frozen independently of benchmark outcomes, pass `--prm module:factory`. The trusted local factory receives the configuration’s `prm` object and returns a function that scores the decoded prompt, prefix and observed branch together at each depth. Return `scalar`, both `levels` and `quantiles`, or all three fields for every observation. For quantiles, use one grid spanning [0, 1].

### Retaining the same observations for later PRM scoring

Add `--save-observations` during collection to retain the branch token IDs needed for split-specific PRMs. The collector writes `observations.jsonl` in `rows.csv` order. Each row contains `question` and ten `observed_ids` lists in feature-slot order, each limited to 64 pre-answer tokens. Keep the original prefix file and tokenizer.

Join on `question`. For slot b and depth h in {16, 64}, decode `prompt_ids + prefix_ids + observed_ids[b][:h]` together using the collector’s tokenizer settings. Train each adapted PRM externally on its assigned training questions, score these same inputs and write the [split exports](#external-prm-outputs).

## Generator inputs

The [readout implementation](../trajuq/appendix_math.py) accepts the collector’s files or equivalent exports. Each directory covers all 500 questions for one generator.

| File | Contents |
|---|---|
| `meta.json` | `dataset` set to `math500`, `model` set to `Qwen/Qwen3.8-27B` or `google/gemma-4-E4B-it`, and `depths` set to `[16, 64]` |
| `rows.csv` | One row per `question` with `outer_fold`, `inner0` through `inner4` as above, and independent continuation counts `failures` and `count`. Use integers with `count > 0` and `0 ≤ failures ≤ count`. |
| `states.npy` | Shape (500, 10, 2, D). States at depths 16 and 64, capped at the last usable pre-answer token. |
| `branch_failure.npy` | Shape (500, 10). Binary failure indicators for completed feature branches used to train the probe. |

Align all arrays to `rows.csv`. Keep the same branch order across depths and scorers. The two-branch query uses the first two slots.

## External PRM outputs

Use Qwen2.5-Math-PRM-7B as the backbone for both PRMs. Supply uncalibrated success scores for the same partial branches and depths as the probe states.

- **Scalar.** Store native success probabilities in `scalar.npy` with shape (500, 10, 2).
- **CondOT.** Store conditional optimal transport outputs in `condot.npz`. Supply Q ≥ 2 strictly increasing `levels` in [0, 1] and nondecreasing success `quantiles` in [0, 1] with shape (500, 10, 2, Q). To integrate the quantiles, provide Q nonnegative `weights` summing to one or include both endpoints 0 and 1 for trapezoidal integration.

Set `scalar_scope` or `condot_scope` in `meta.json` for each requested PRM. Use `external` for a scorer frozen independently of all benchmark outcomes and put its file in the generator directory. Use `split` for a scorer adapted on MATH-500. Each split file contains all 500 rows in the same order, scored by a model trained only on the indicated questions.

| Example directory within a generator | Training questions for the PRM |
|---|---|
| `fold_0/outer/` | All training questions for outer fold 0 |
| `fold_0/exclude_2/` | The same questions except inner group 2 |
| `fold_0/exclude_1_2/` | The same questions except inner groups 1 and 2 |

For each outer fold, supply the outer fit, all five single exclusions and all ten pairs in increasing order. Use the same filenames in every directory. These exclusions keep each inner validation group out of PRM training.

## Fitting and reporting

Within each training split, the script fits the PCA and logistic probe on depth-64 branch states and applies it at both depths. Each question has unit probe weight, split equally across ten branches. For PRMs, the script calibrates success separately at each depth against independent training-prefix counts, weights each branch equally and converts calibrated success to failure. For validation group h, the probe and calibration maps exclude h. When scoring readout-training group j, they exclude both j and h.

The learned mean (M) and TrajUQ (T) share scores, independent labels, folds and tuning budgets. Both fit at K=10 and H=64. For J.1, T also scores the first two branches with the fitted ten-branch probe, readout and shrinkage. M keeps all ten branches. J.2 uses ten branches for both readouts.

| Output | Contents |
|---|---|
| `math.csv` | J.1 Bernoulli Brier scores, T minus M and the paired 95% interval by generator and branch budget |
| `scorers.csv` | J.2 results at K=10 for all requested scorers, written when at least one PRM is supplied |
| `predictions.csv` | Held-out `M10` and `T10` probabilities by question, generator and scorer, plus `T2` for the probe |
| `tuning.csv` | Candidate losses, shrinkage and selected settings by fold and arm |
| `run.json` | Generators, protocol, score sources and resampling settings |

The reports average Brier loss over all 500 questions. Differences use unscaled Brier units. The script holds predictions fixed and computes percentile intervals from 2,000 paired bootstrap draws of whole questions with seed 20260815.
