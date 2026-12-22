# Selected core routines

Use [readout_core.py](readout_core.py) to compute TrajUQ representations, kernels and blended predictions from probe scores and fitted parameters.

| Routine | Paper reference | Operation |
|---|---|---|
| `level_and_center` | Section 4.1, Eq. (2) | Compute the endpoint mean O and center each score coordinate across branches to form U. |
| `mean_kernel` | Section 4.2, Appendix B.3 | Apply a Gaussian kernel to the standardized logit of O. |
| `distribution_kernel` | Eqs. (5)–(6) | Average point similarities, compute embedding distances and apply a Gaussian kernel. |
| `joint_kernel` | Eq. (3) | Combine the two kernel matrices elementwise as `0.5 * K_O * (1 + K_U)`. |
| `blend_prediction` | Section 4.2, Appendix B.5 | Clip the readout to [0, 1] and blend it with O using the fitted coefficient α. |

## Inputs and training scope

Supply finite failure probabilities in [0, 1] with the same branch order in both arrays.

- `endpoint_scores` has shape `(records, branches)`.
- `depth_scores` has shape `(records, branches, selected_depths)`. The selected depths may omit the endpoint.

Each centered vector in U has mass 1/K for K branches. The distribution kernel averages over all pairs, including diagonal pairs in self-comparisons. Query and reference records may have different branch counts.

Estimate transforms and positive squared bandwidths on the training split and reuse them for queries (Appendices B.3 and B.7). The mean kernel clips O before taking logits and requires a positive logit scale. The distribution kernel centers the probabilities across branches before scaling each coordinate. For nested tuning, multiply the mean and outer distribution squared bandwidths by the selected β. Keep the point kernel's squared bandwidth at the training median.

## Run the illustration

Run these commands from `core/`.

```sh
python -m pip install -r requirements.txt
python -B example.py
```

The [example](example.py) prints O, centered vectors and kernel matrices for three synthetic records with illustrative scales. Records 0 and 1 have the same endpoint mean and different dispersion. Records 0 and 2 have the same centered variation and different means.

## From kernels to predictions

Use the [archived-score example](../README.md#fit-and-evaluate-on-archived-scores) to fit and evaluate M and T. The [QA pipeline](../README.md#qa-pipeline) also covers state collection, probe fitting, nested selection and scoring.
