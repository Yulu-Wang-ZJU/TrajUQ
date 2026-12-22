# Public dataset subset

`questions.jsonl` contains 540 questions for the QA pipeline, with 180 each from MMLU-Pro, StrategyQA and TriviaQA. Each row includes the question, reference answers, source identifiers and question-level folds.

The collection groups in [collection_splits.csv](collection_splits.csv) contain 110, 35 and 35 questions per task (Appendix B.1). [scripts.prepare_questions](../scripts/prepare_questions.py) joins these groups to the question records by `source_key`. The upstream split or category is recorded separately in `source_split`.

Evaluation uses the five outer folds in `question_fold_ids` (Appendix B.6). Each fold holds out 36 questions per task and divides the other 144 into five inner groups. All prefixes and model configurations for a question share its fold assignments. The [single-fold example](../examples/) uses StrategyQA outer fold 0.

The following fields describe each question.

- `task`: `mmlu_pro`, `strategyqa`, or `triviaqa`.
- `source`: the upstream dataset identifier used for the selected records.
- `source_key`: the unique key linking each question to its folds, collection group and branch IDs.
- `original_id`: the upstream question ID (`qid`).
- `source_split`: the source split/category label from the selected record.
- `question_text`: the question text.
- `options`: a list of choices for MMLU-Pro and `null` for StrategyQA and TriviaQA.
- `reference_answer`: an option letter for MMLU-Pro, yes or no for StrategyQA, or a JSON-encoded list of aliases for TriviaQA.
- `reference_answers`: the TriviaQA alias list, or a one-element list containing `reference_answer` for the other tasks.
- `question_fold_ids`: an `outer_fold` integer and an `inner_fold_ids` list with five entries, indexed by outer fold. The entry for the question's own outer evaluation fold is `-1`; the other entries give its inner group within the corresponding outer-training scope.
- `source_category`: the MMLU-Pro category, present only for MMLU-Pro rows.

`dataset_manifest.json` records the schema, counts, and upstream source URLs. Redistribution terms and required attribution are documented in [`LICENSES.md`](LICENSES.md).
