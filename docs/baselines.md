# Table 2 uncertainty baselines

Run from the repository root with one completed node per model–task pair and a new output directory. This [offline example](../README.md#check-the-pipeline-offline) runs the five CPU methods on all five outer folds.

```sh
python -m scripts.baselines --nodes runs/node --out runs/cpu-baselines
```

Use `--folds 0` for one fold. For the full study, list all 39 node directories together after `--nodes`. The code fits probes within each node and calibrates across the supplied nodes with [equal weight per question](protocol.md#question-weights-for-subsets). A single-node run calibrates on that node alone.

Each prefix has two disjoint pools of ten feature continuations, F_A and F_B. The first five methods below run on CPU by default. The remaining five require a local natural language inference (NLI) model.

| CLI key | Table 2 method | Input and native score |
|---|---|---|
| `ln_nll` | LN-NLL | Mean length-normalized NLL across F_A at H = 64 |
| `eigenscore` | EigenScore | Mean log₁₀ spectrum of the F_A covariance at H = 64, regularized by 10⁻³I |
| `effective_rank` | Effective Rank | Entropy of normalized F_A singular values at H = 64 after flooring at 10⁻⁸ |
| `sample_consistency` | Sample Consistency | One minus the largest normalized-answer frequency in F_B |
| `current` | Current-prefix Probe | Weighted binomial logistic regression on standardized prefix states after whitened PCA with 32 components |
| `sep_probe` | SEP-style Probe | Mean H = 16 probe score for high semantic entropy in F_A |
| `semantic_entropy` | Semantic Entropy | Entropy of bidirectional entailment clusters in F_B with weights proportional to exp(−mean NLL) |
| `kle` | KLE | Heat-kernel entropy of the F_B semantic graph at t = 0.3 |
| `semantic_density` | Semantic Density | One minus the F_B density at the answer with the lowest mean NLL |
| `semantic_renyi_qtn` | SRE-UQ | Adjusted semantic Rényi-2 entropy of F_B with a training-selected penalty |

The exporter tags baseline rows with `protocol=fixed`, `K=10` and `H=64` for the Table 2 comparison. Inputs and observation costs vary by method (Appendix C.1). [Cross-fitting](protocol.md#table-2-and-budget-scan) supplies the matched M and T predictions.

## Optional semantic methods

Replace `runs/qwen7_strategyqa` with your [collected nodes](collection.md#model-collection). Point `--nli-model` to a local [DeBERTa-v2-xlarge-mnli](https://huggingface.co/microsoft/deberta-v2-xlarge-mnli) snapshot and check its revision against the Appendix C.1 prefix `2b65bccdedce`. The loader uses the local directory as supplied.

```sh
python -m pip install -r requirements-baselines.txt
python -m scripts.baselines --nodes runs/qwen7_strategyqa --out runs/semantic-baselines --methods sep_probe semantic_entropy kle semantic_density --nli-model /path/to/deberta --device cuda:0
```

The evaluator uses the slow tokenizer, a 512-token limit and batches of 16. It expects contradiction, neutral and entailment in that order. CUDA uses float16. The default CPU mode uses float32.

For SRE-UQ, add the [upstream checkout](https://github.com/pragasv/semantic-entropy-UQ-/tree/49fcc0c02db409827e833641798ee2e8a0c4d307) to `PYTHONPATH` and check both imports. On Linux, run

```sh
export PYTHONPATH="/path/to/semantic-entropy-UQ-${PYTHONPATH:+:$PYTHONPATH}"
python -c "from uq_utils_new import utils_qcm, utils_UQ"
python -m scripts.baselines --nodes runs/qwen7_strategyqa --out runs/sre --methods semantic_renyi_qtn --nli-model /path/to/deberta --device cuda:0
```

The QTN backend uses 363 operators, 200 perturbations and seed 42. It calls `uq_utils_new` for response uncertainty when mean NLLs vary. For ten identical mean NLLs, it sets uncertainty to zero and normalizes the clipped sequence probabilities.

## Combining the outputs

For all ten methods, run the CPU, semantic and SRE-UQ commands on the same model nodes and outer folds. Pass all three output directories together after `--baselines` to [scripts.tables](tables.md). With `--nli-model`, the [pipeline driver](pipeline.md) runs all five optional methods together in one directory and requires the SRE-UQ checkout.

## Data and verification

Use the [collection files](collection.md#files-and-units) in `rows.csv` order. In each `responses.jsonl` record, `feature_responses` holds F_A and `responses` holds F_B. Each group needs ten distinct branch IDs, normalized answers, mean NLLs and sequence NLLs. The implementation orders responses by numeric branch ID before clustering and uses only outer-training rows from `labels.csv` for fitting and selection.

In `predictions.csv`, use `prediction` for Brier and NLL and `ranking` for AUROC. Current-prefix Probe supplies its probability for both. For the other nine methods, `selection.json` records inner out-of-fold NLL and Brier scores, the selected calibrator and its refitted coefficients.

- **Calibration.** Compare identity, temperature and positive-slope Platt maps by inner out-of-fold NLL. Among maps within 0.0001 of the minimum, prefer lower Brier, then lower complexity, then name.
- **SEP-style Probe.** For each training split, choose the semantic entropy threshold that minimizes within-class squared error and fit the probe. During inner calibration, scores for training group j exclude both j and the validation group. The final calibrator uses out-of-fold training scores.
- **SRE-UQ.** Compute scores for penalties 5, 15, 25, 50, 75 and 100 from the same ten completed responses. Select by count-weighted AUROC within model, task and position strata, weighting eligible strata by trial mass. In each inner split, the training groups select one penalty for calibration and validation. The full outer training set selects the penalty for the final fit and held-out predictions.

The [baseline tests](../tests/test_baselines.py) cover spectral scores, disjoint pools, semantic scores with a mock NLI evaluator and LN-NLL calibration on synthetic inputs.
