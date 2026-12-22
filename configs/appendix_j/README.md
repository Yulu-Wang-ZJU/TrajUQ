# Appendix J configuration templates

Copy the template for your experiment and generator to a local settings directory. Run the linked commands from the repository root. Relative paths resolve from the working directory.

| Experiment | Template | Also supply |
|---|---|---|
| J.1–J.2 · MATH-500 with Qwen3.8-27B | [collect_math_qwen.json](collect_math_qwen.json) | [Qwen-tokenized prefixes](../../docs/appendix_math.md#collecting-local-observations) |
| J.1–J.2 · MATH-500 with Gemma 4-E4B-it | [collect_math_gemma.json](collect_math_gemma.json) | [Gemma-tokenized prefixes](../../docs/appendix_math.md#collecting-local-observations) |
| J.7 · Online MATH-500 | [online_math500.json](online_math500.json) | [500 formatted questions](../../docs/appendix_online.md#inputs-and-command) |
| J.7 · Online StrategyQA | [online_strategyqa.json](online_strategyqa.json) | [180 formatted questions](../../docs/appendix_online.md#inputs-and-command) and multiple evaluation seeds |

## Before starting a run

Replace each `null` and fill each empty list. For online runs, expand the split placeholder as described below.

1. Point `backend.checkpoint` to the matching local checkpoint. Set `dtype` and `device_map` for your hardware. The optional `attention` field defaults to `sdpa`.
2. Match `backend.marker` to the literal answer marker in the prompt format. Set `backend.generation` to the [sampling overrides](../../docs/online_backend.md#backend-configuration) or `{}` to inherit checkpoint settings.
3. For MATH-500, set `backend.grader` to a trusted local `module:callable` that takes generated text and the reference answer and returns a Boolean. StrategyQA defaults to the QA grader.
4. Keep the full configuration with the local inputs, checkpoint revision and grader version. Run summaries include only selected settings.

## Offline collection for J.1 and J.2

Set `seed` to an integer. Use positive integers for `max_new_tokens` per full continuation and `label_draws` per question. Supply one prefix file per tokenizer with `outer_fold` and `inner0` through `inner4` for each question. The [collector](../../docs/appendix_math.md#collecting-local-observations) samples ten feature branches per prefix and records states at depths 16 and 64 within the full generation budget.

For a frozen external PRM, pass `--prm module:factory` and fill `prm` according to the factory’s interface. For a PRM adapted per split, [save the observations](../../docs/appendix_math.md#retaining-the-same-observations-for-later-prm-scoring) during collection and supply aligned outputs for each training split. Choose the readout protocol and PRM calibration in the [analysis command](../../docs/appendix_math.md#commands).

## Online controller for J.7

Set `questions` to the task JSONL path and `backend.add_special_tokens` to a Boolean. Set `backend.scorer_seed` and `training_seed` to integers, and `backend.scorer_branches` and `label_draws` to positive integers. Supply distinct integer evaluation `seeds`, at least two for StrategyQA.

Replace `<test_fold_id>` with one string key per integer test fold ID. For each key, assign every other fold exactly once across the integer lists `scorer`, `fit` and `tune`. Allocate at least one scorer fold, two fit folds and one tune fold.

Use the [online settings guide](../../docs/appendix_online.md#settings) to set `fit_k`, `readout_grid`, `thresholds`, `threshold_tie_break`, `random_restart_probability` and `random_observation`. The [controller](../../trajuq/appendix_online.py) fixes the prefix length, score depths, two-branch observation and total token cap for each task.

## QA comparisons for J.3–J.6

Use existing QA nodes and command-line options. The [QA commands](../../docs/appendix_j.md#starting-from-qa-nodes) cover J.3 (`--experiment kernel`), J.5 (`--experiment supervised`) and J.6 (`--experiment bandwidth`). For J.4, pass three Qwen2.5-7B-Instruct nodes to the [transfer command](../../docs/appendix_transfer.md#inputs-and-command). Keep Appendix J templates in this subdirectory so the study driver sees only the 13 QA configurations at the top level.
