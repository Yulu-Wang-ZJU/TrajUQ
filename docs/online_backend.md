# Local generation backend for Appendix J

[LocalGenerator](../trajuq/online_backend.py) loads a Hugging Face causal language model and tokenizer from a local checkpoint with remote code disabled. Install the [model dependencies](../requirements-models.txt) and use a Transformers build that supports the checkpoint. Supply a compatible adapter for models that require a different loader or prompt interface. Allow enough context for the prompt and the full generation budget.

## Backend configuration

Set these fields in the `backend` object of the [online controller settings](appendix_online.md#settings) or [MATH-500 collection settings](appendix_math.md#collecting-local-observations).

| Key | Meaning |
|---|---|
| `checkpoint` | Local directory with the weights, tokenizer and configuration for the declared generator |
| `dtype` | `bfloat16`, `float16` or `float32`. CPU loading uses `float32`. |
| `device_map` | `single` for one device or `auto` for automatic placement on supported hardware |
| `attention` | Optional attention implementation, default `sdpa` |
| `generation` | Sampling overrides. Use `{}` to inherit checkpoint settings. Supported keys are `temperature`, `top_p`, `top_k`, `repetition_penalty`, `eos_token_id`, `min_p`, `typical_p` and `no_repeat_ngram_size`. |
| `marker` | Nonempty literal string that starts the answer in generated text. Match the prompt format exactly. |
| `add_special_tokens` | Boolean tokenizer option for formatted online prompts. Offline MATH-500 collection takes token IDs directly. |
| `grader` | Trusted local `module:callable` that takes generated attempt text and the reference answer and returns a Boolean. Required for MATH-500. StrategyQA defaults to the [QA adapter](../trajuq/collection/task_adapters.py). |
| `scorer_seed`, `scorer_branches` | Online only. Integer scorer seed and positive integer number of branches per scorer-training prefix. |

For MATH-500, choose a grader that extracts answers and checks mathematical equivalence. A continued attempt includes its reasoning prefix. A restart supplies only the new attempt. Keep grading dependencies local and use trusted Python modules for graders and custom factories.

## Decision-time observations

The caller sets each segment’s token limit. Reaching the limit pauses generation. A sampled end-of-sequence (EOS) token ends the attempt even if it lands at the limit. The backend searches the generated prefix and branch for the answer marker, excluding the prompt.

| Available input | Boundary rule |
|---|---|
| Unfinished online window | Use the reasoning tokens up to the marker or window limit. The marker may appear in a later segment. |
| Completed online branch | Require exactly one marker, even when EOS lands at the limit. An unmarked direct answer can be graded but supplies no branch score. |
| Full offline MATH-500 feature branch or online scorer-training branch | Require exactly one marker, including on length-capped branches. Search the full continuation before capping the observation so a marker spanning the horizon is excluded. |

Exclude tokens that cross the marker. The backend returns no usable state if the prefix contains a marker, multiple markers occur or the reasoning segment is empty. Scorer training skips that branch. Offline MATH-500 collection stops. Online evaluation applies the [no-score rule](appendix_online.md#training-and-decisions) and counts every generated token.

Across online folds, the backend reuses the frozen checkpoint and fits a fresh [PCA and logistic probe](../trajuq/probe.py) on the designated scorer questions. It pairs each branch’s last usable state up to the task horizon with the failure indicator of the full attempt. Each eligible question contributes unit weight across its usable branches. The probe requires more than 32 examples, at least 32 state coordinates and both outcomes. It scores both observation depths, using the last available pre-answer state for a short branch.
