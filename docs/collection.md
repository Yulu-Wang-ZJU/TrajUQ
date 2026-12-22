# Collecting one QA node

A node covers one checkpoint and one task. Run the commands from the repository root and give each node its own directory. The collector calls `scripts.prepare_questions` to match the [540 questions](../dataset/README.md) to their collection groups and select the requested task.

### Offline wiring check

```sh
python -m scripts.collect --config configs/Qwen2.5_7b.json --dataset strategyqa --out runs/example --smoke
```

Use `--smoke` to check the pipeline offline with the Qwen2.5-7B configuration and StrategyQA. This mode uses five question IDs per outer fold and five prefixes per question. It generates synthetic responses, token counts, likelihoods and states using character tokens and deterministic causal features. Both backends share the prefix, partition, boundary, grading and storage code. The collector marks these software checks with `is_smoke=true`. Use model collection for scientific comparisons.

### Model collection

Install the [model dependencies](../requirements-models.txt) and obtain the configured checkpoint. A full node requires 180 anchors and 27,000 continuations.

```sh
python -m scripts.collect --config configs/Qwen2.5_7b.json --dataset strategyqa --out runs/qwen7_strategyqa --local-files-only
```

Omit `--local-files-only` to allow Hugging Face downloads. To use a specific local snapshot, add `--checkpoint /path/to/local/snapshot`. The loader uses that directory directly, so choose the revision listed in the [checkpoint configuration](../configs/).

The collector uses temperature 0.7 and top-p 0.95. It requests at least one new token and caps generation at 256 tokens for MMLU-Pro, 192 for StrategyQA and 128 for TriviaQA. The collector uses `runtime.generation_batch_size` from the checkpoint configuration and defaults to 1 when the field is absent. The supplied Llama 3.1, Yi 1.5 and Qwen2.5-72B configurations set it to 4.

| Family | Top-k | Repetition penalty | Stop IDs |
|---|---:|---:|---|
| Qwen2.5 | 20 | 1.05 | Checkpoint EOS rule |
| Llama-3.1 and Yi-1.5 | 50 | 1.0 | Checkpoint EOS rule |
| Gemma3 | 64 | 1.0 | 1 and 106, with padding ID 1 |

The tokenizer EOS ID provides the fallback stop rule and default padding ID. Each response includes the first stop token and excludes subsequent padding. See `generation` in `meta.json` for the resolved settings and sources of the stop and padding IDs.

Each prefix gets 20 feature continuations and ten independent label continuations. Seeds depend on task, question key, prefix position, pool and branch. All checkpoints use the same [ordered feature A slots](../trajuq/collection/branch_ids.csv) for each of the 2,700 question–prefix pairs. Feature B takes the remaining ten branches. Smaller budgets use the first K slots of A.

### Answer boundaries

The collector searches only newly generated tokens for the literal marker `Final Answer:`. It excludes any token that overlaps the marker from the usable reasoning.

- **Anchor prefixes.** Keep the prompt and add 10%, 25%, 50%, 75% or 90% of the full generated anchor length. The collector rounds each fraction to the nearest token, applies a minimum of one token and caps the result at the last pre-marker token. Two positions can share a prefix.
- **Feature A states.** At each requested depth, use the final-layer state at the last available pre-marker token up to that depth.
- **Answer grading.** The grader reads the complete answer, takes the last valid `Final Answer` or `Correct Answer` declaration and falls back to the last nonempty line. The failure count includes unparsed answers and parsed answers judged incorrect. The collector records format compliance separately.

### Strict boundary diagnostics

In the default `--boundary strict` mode, the collector checks each anchor and feature A branch for exactly one literal marker after nonempty reasoning (Appendix B.1). A full node has 180 anchors and 9,000 A branches. **The first violation stops collection.** `progress.json` retains the last committed prefix. The collector writes `meta.json` only after the entire node finishes. The independent label pool uses the answer grader separately.

1. Read the error for the task, question key, seed, token count and boundary violation. Feature errors also give the prefix and branch ID.
2. Check the prompt, tokenizer, checkpoint revision, sampling settings, stop IDs and length cap against Appendix B.1. Preserve the question, branch and seed. A deterministic error can recur on resume. Start a fresh directory if you change the environment or generation settings.
3. To diagnose malformed generations separately, use `--boundary prefix-fallback` in a new directory. This mode uses the prompt alone for malformed anchors and the existing prefix state for malformed A branches. Inspect `anchor_fallbacks` and `branch_fallbacks` for counts. Model comparisons require strict nodes.

### Resuming and matching collections

Repeat the original command with the same settings and output directory to resume after the last committed prefix. Keep one writer per node. Start independent runs in fresh directories so each collection retains its own identity.

| Field | How to use it |
|---|---|
| `collection_protocol` | `qa-b1-v1` identifies the anchor placement rule above. Keep unversioned strict nodes in a separate run because their site placement is unknown. |
| `run_id` | Identifies the settings, questions, branch mapping, anchor rule and resolved generation settings. Identical inputs can produce the same ID. |
| `collection_id` | Identifies one collection instance. A fresh run creates this ID in `progress.json`, preserves it on resume and copies it to `meta.json` on completion. |

Keep the original manifest, arrays and labels together. The [reporting commands](protocol.md#files-and-evaluation) match both IDs to the manifests from fitting. Use older nodes that lack `collection_id` in a separate run with their original outputs. The loader issues a warning for these nodes.

### TriviaQA selection inputs

For the ten feature A candidates at P025, the model backend saves `mean_token_entropy` in `responses.jsonl`. This scalar averages token entropy over the full continuation, including the answer, using the distributions after generation processing. [GUARD-style selection](candidate_selection.md#candidate-scores) uses this mean. The short-branch methods use pre-answer states.

### Files and units

`rows.csv` gives the question source key and prefix position for each array row. N counts prefixes and D is the checkpoint's hidden width.

| File | Contents |
|---|---|
| `states.npy` | N × 10 × 4 × D feature A states at depths 8, 16, 32 and 64 |
| `current.npy` | N × D prefix states before sampling |
| `branch_failure.npy` | N × 10 feature A failure indicators for probe training |
| `labels.csv` | Independent label counts per prefix. `count` gives trial count, `failures` counts incorrect or unparsed answers, `unparsed_count` counts extraction failures and `format_valid_count` tracks format compliance. See [outcome composition](screening.md#outcome-composition). |
| `costs.npy` | N × 10 pre-marker lengths for state selection |
| `raw_lengths.npy` | N × 10 generated lengths for observation costs. Sum min(H, length) over the first K slots. |
| `ln_nll.npy` | Mean negative log probability in nats from raw logits over up to the first 64 generated tokens per A branch |
| `responses.jsonl` | Normalized answers, parse sources, format validity, branch IDs, lengths and full-continuation likelihoods for A (`feature_responses`) and B (`responses`) |
| `meta.json` | Collection ID, settings fingerprint, collection protocol, sample counts and boundary policy |
