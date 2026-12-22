# Online stopping and restarting

Appendix J.7 compares single generation, random restart, mean-guided restart (M) and TrajUQ-guided restart (T) by final-answer accuracy and **total generated tokens per question**. M and T observe the current branch and one auxiliary branch from the same prefix. Each policy can restart at most once from the original prompt.

| Task | Generator | Prefix tokens | Score depths | Total token cap | Study scope |
|---|---|---:|---|---:|---|
| `math500` | `Qwen/Qwen3.8-27B` | 512 | 16, 64 | 65,536 | 500 questions |
| `strategyqa` | `Qwen/Qwen2.5-72B-Instruct` | 16 | 8, 16 | 192 | 180 questions and multiple seeds |

## Inputs and command

Copy the [StrategyQA](../configs/appendix_j/online_strategyqa.json) or [MATH-500](../configs/appendix_j/online_math500.json) template and [complete every placeholder](../configs/appendix_j/README.md#online-controller-for-j7). Use the matching local weights, task prompts and grader. Each command runs live generation, training and held-out evaluation with the [local generation backend](online_backend.md). Run from the repository root with a new output directory.

```sh
python -m scripts.appendix_online --task strategyqa --config /path/to/online_strategyqa.json --out runs/strategyqa-online
python -m scripts.appendix_online --task math500 --config /path/to/online_math500.json --out runs/math500-online
```

Supply one JSONL record per question with a unique nonempty string ID in `question`, a formatted `prompt`, the grader’s `reference_answer` and an integer `outer_fold`. If present, `task` must match the command. Keep a question in the same fold across all seeds.

## Settings

Create one JSON configuration per task. Relative paths resolve from the working directory.

| Key | Required value |
|---|---|
| `task`, `questions` | Task name and path to its full question JSONL file |
| `model` | Exact generator ID from the table above. The controller checks this ID and the number of distinct questions. |
| `backend` | Task-specific [backend settings](online_backend.md) |
| `splits` | One key per test fold, written as a string. Partition all other fold IDs into nonempty integer lists named `scorer`, `fit` and `tune`. Assign at least two folds to `fit`. |
| `training_seed`, `seeds` | Integer training seed and a nonempty list of distinct integer evaluation seeds. StrategyQA requires at least two evaluation seeds. |
| `fit_k`, `label_draws` | Training width (2 or 10) and a positive integer number of independent continuations per eligible fit prefix. M and T always observe two branches at decision time. |
| `readout_grid` | Nonempty ordered list of positive `[beta, lambda]` pairs, the squared-bandwidth multiplier and ridge penalty for both readouts |
| `thresholds` | Nonempty list of risk cutoffs in [0, 1] for separate selection by M and T |
| `threshold_tie_break` | On equal accuracy, `tokens` favors fewer generated tokens and `restarted` favors fewer restarts. Remaining ties favor the higher cutoff. |
| `random_restart_probability` | Probability in [0, 1] for an independent restart coin toss |
| `random_observation` | `prefix` decides immediately after the prefix. `pair` observes and pays for the same two branches as M and T. |

## Training and decisions

For each test fold, the [controller](../trajuq/appendix_online.py) assigns disjoint groups of questions to three training stages.

1. **Scorer.** Train the branch scorer on `scorer` questions only.
2. **Readouts.** On `fit` questions, score the same branches for M and T and estimate failure rates from independent continuations. Keep prefixes with scores on all `fit_k` branches across at least two folds. Hold out each eligible fit fold in turn and use out-of-fold squared error to select each readout’s grid setting and blend with the endpoint mean. Refit on all eligible fit questions.
3. **Thresholds.** On `tune` questions with scores for both branches, evaluate continuation and restart. At least one such question is required. Select each cutoff to maximize final-answer accuracy with the configured tie rule. Freeze the scorer, readouts and cutoffs before testing.

At test time, each guided policy restarts when its predicted risk **strictly exceeds** its own cutoff. The controller fixes both decisions before generating suffixes or grading answers. Policies taking the same action from the same observation share the sampled suffix. A restart uses the remaining budget. Single generation uses one uninterrupted request with the full cap.

If the prefix ends the attempt, return the completed answer. If either branch lacks a usable pre-answer state, both guided policies keep the current attempt. A completed attempt needs no more tokens. Keep all such questions in the evaluation. The random policy follows its configured observation point and coin toss whenever the prefix is unfinished.

Charge each policy for its prefix, current branch, auxiliary branch, continuation and restart. The prefix and current counts already include discarded tokens. Subtract spent tokens before requesting another segment. Exclude prompt tokens, scoring passes and training simulations. The [observation budget scan](budget.md) counts only tokens used to observe branches.

## Local backend interface

The default factory is `trajuq.online_backend:build`. To use a trusted local adapter, pass `--backend module:factory`. The factory takes `(task, backend_settings)` and returns an object with the following methods.

| Method | Contract |
|---|---|
| `prepare(fold, scorer_questions)` | Train the fold’s scorer on the supplied records. |
| `encode(prompt)` | Return prompt token IDs. |
| `generate(context, limit, seed)` | Return one to `limit` new token IDs and a finished flag. Exclude prompt and padding. Flag early termination and EOS, even at the limit. A segment limit alone pauses generation. |
| `score(context, branch, depths)` | For an unfinished window, return two pre-answer failure probabilities or `None` if no usable state exists. Context includes prompt and prefix. |
| `score_completed(context, branch, depths)` | Optional. Return two failure probabilities for a completed branch with one explicit marker and usable reasoning before it. Return `None` otherwise. The controller treats completed branches as unscored when this method is absent. |
| `correct(question, generated)` | Grade the final generated attempt against the reference. The input excludes the prompt and any discarded attempt. |

## Reports

| File | Contents |
|---|---|
| `decisions.csv` | Question, test fold, seed, policy, action, correctness and token counts. Guided rows also include threshold, available risk and both branch statuses. |
| `calibration.csv` | Readout parameters, cutoff and split counts by test fold and arm |
| `by_seed.csv` | Question averages by seed and policy |
| `policies.csv` | Equally weighted seed averages of accuracy (%), total tokens per question and restart fraction |
| `run.json` | Task design, question count and policy settings. Retain the full backend configuration separately. |

The `current_status` and `auxiliary_status` fields use `prefix_finished`, `window_scored`, `window_unscored`, `completed_scored` or `completed_unscored`. To count skipped observations, use one guided policy per question and seed because M and T share the same pair. An unscored status can reflect a missing marker or an empty reasoning segment.
