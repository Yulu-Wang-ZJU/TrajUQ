# Appendix J.4 · Transfer to a held-out QA task

Appendix J.4 trains readouts on two QA tasks and evaluates them on the third using Qwen2.5-7B-Instruct throughout. The learned mean (M) uses the endpoint mean. TrajUQ (T) also uses the empirical distribution of centered score pairs. Both readouts use ten feature A branches per prefix, with scores at depths 16 and 64 (H=64).

## Inputs and command

Supply three completed [collection directories](collection.md#model-collection) from the checkpoint revision in `configs/Qwen2.5_7b.json`. Use the strict answer boundary, all 180 questions per task and five prefix positions per question. Run from the repository root with a new output directory.

```sh
python -m scripts.appendix_transfer --nodes runs/qwen7_mmlu_pro runs/qwen7_strategyqa runs/qwen7_triviaqa --out runs/transfer
```

The command fits a fresh probe and both readouts from saved states and outcomes for each rotation.

| Held-out task | Training tasks |
|---|---|
| MMLU-Pro | StrategyQA and TriviaQA |
| StrategyQA | MMLU-Pro and TriviaQA |
| TriviaQA | MMLU-Pro and StrategyQA |

## Training and evaluation

The [transfer script](../trajuq/appendix_transfer.py) applies the [QA protocol](protocol.md) to the pooled source tasks.

1. Group source questions by `outer_fold` for five-way tuning. Keep each question’s prefixes and branches together.
2. Fit the scaler, whitened PCA and logistic probe on depth-64 source states and branch failures, with probe weight 1/650 per branch. For validation group h, exclude h from probe training. To score readout-training group j, exclude both h and j.
3. Select the bandwidth, ridge penalty and shrinkage separately for M and T using the nine Appendix B.7 settings, out-of-fold source predictions and independent source counts. Refit each readout on source scores that exclude each question’s own group. Fit the final probe on all source questions.
4. Freeze the entire pipeline and predict on all target states. Use independent target counts only after prediction to compute Bernoulli Brier loss. Target feature-branch failures stay outside the fit.
5. Give each target question equal weight. With predictions fixed, resample whole questions in 2,000 paired bootstrap draws using seed 20260815. The 2.5th and 97.5th percentiles of the paired Brier differences (T minus M) give the 95% interval.

## Reports

| File | Contents |
|---|---|
| `transfer.csv` | Target, sources, both Brier scores, paired difference and 95% interval in Brier units, and collection protocol, including [unversioned collections](appendix_j.md#starting-from-qa-nodes) |
| `predictions.csv` | M and T probabilities per target question and prefix. `dataset` identifies the target. |
| `tuning.csv` | Source grid, shrinkage, validation error and selected setting by arm and rotation |
| `run.json` | Checkpoint, revision, collection IDs, collection protocol, source groups and resampling settings |
