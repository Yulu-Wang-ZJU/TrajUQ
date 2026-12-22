"""Raw uncertainty scores from the collector's disjoint feature pools."""
from collections import Counter
import json
from pathlib import Path
from functools import lru_cache

import numpy as np

from ..crossfit import masks
from .statistics import (
    canonical_answer, clean_text, effective_rank_official,
    eigenscore_official_cache_interface, format_options, semantic_density,
    semantic_entropy, strict_greedy_semantic_ids, weighted_heat_kle,
)
from .selection_runtime import QTN_LAMBDAS
from .qtn_paper_equation7 import adjusted_semantic_renyi2

CPU_METHODS = ("ln_nll", "eigenscore", "effective_rank", "sample_consistency", "current")
NLI_METHODS = ("sep_probe", "semantic_entropy", "kle", "semantic_density", "semantic_renyi_qtn")
NAMES = {
    "ln_nll": "LN-NLL",
    "eigenscore": "EigenScore",
    "sep_probe": "SEP-style Probe",
    "effective_rank": "Effective Rank",
    "sample_consistency": "Sample Consistency",
    "semantic_entropy": "Semantic Entropy",
    "kle": "KLE",
    "semantic_density": "Semantic Density",
    "semantic_renyi_qtn": "SRE-UQ",
    "current": "Current-prefix Probe",
}


def context(record):
    prompt = ["Question: " + clean_text(record["question_text"])]
    if record["task"] == "mmlu_pro":
        options = record["options"]
        prompt += ["Context: " + clean_text(json.dumps(options, ensure_ascii=False)),
                   format_options(options)]
    return "\n".join(prompt)


class LocalNLI:
    """Read an explicit local checkpoint. Never download during evaluation."""
    def __init__(self, path, device):
        import torch
        from transformers import AutoTokenizer, AutoModelForSequenceClassification

        self.device = torch.device(device)
        self.tokenizer = AutoTokenizer.from_pretrained(
            path, local_files_only=True, use_fast=False, fix_mistral_regex=False)
        dtype = torch.float16 if self.device.type == "cuda" else torch.float32
        self.model = AutoModelForSequenceClassification.from_pretrained(
            path, local_files_only=True, torch_dtype=dtype).eval().to(self.device)
        labels = [self.model.config.id2label[i].lower() for i in range(3)]
        if labels != ["contradiction", "neutral", "entailment"]:
            raise ValueError(f"Unexpected NLI label order: {labels}")

    def __call__(self, question, answers):
        import torch

        texts = [f"{question}\nAnswer: {a}" for a in answers]
        pairs = sorted({(a, b) for a in texts for b in texts if a != b})
        values = {(a, a): (0., 0., 1.) for a in texts}
        for start in range(0, len(pairs), 16):
            batch = pairs[start:start + 16]
            p, h = zip(*batch)
            encoded = self.tokenizer(list(p), list(h), return_tensors="pt", truncation=True,
                                     max_length=512, padding=True, pad_to_multiple_of=8)
            with torch.inference_mode():
                logits = self.model(**encoded.to(self.device)).logits
                probs = torch.softmax(logits.float(), dim=-1).cpu().numpy()
            values.update(zip(batch, probs, strict=True))
        return np.asarray([[values[a, b] for b in texts] for a in texts], dtype=np.float32)


@lru_cache(maxsize=1)
def _qtn_assets():
    from uq_utils_new import utils_qcm
    from uq_utils_new.utils_UQ import try_rishab_UQ
    from .qtn_canonical_backend import precompute_frozen_perturbations
    operators = np.asarray(utils_qcm.generate_hamiltonians(7, [1, 2, 3], 363), dtype=np.complex128)
    return operators, precompute_frozen_perturbations(operators), utils_qcm, try_rishab_UQ


def response_uq(average_nll):
    """Deterministic QTN backend from the frozen comparison, in branch-ID order."""
    if np.all(average_nll == average_nll[0]):
        return np.zeros(10)
    from scipy.interpolate import interp1d
    from statsmodels.nonparametric.bandwidths import bw_silverman
    from .qtn_canonical_backend import selected_only_mean_first_order_modes
    from .qtn_canonical_nullspace import canonical_nullspace_from_qcm
    from .qtn_canonical_selection_optimized import select_canonical_hamiltonian_optimized
    from .qtn_vectorized_backend import vectorized_qcm_upper_triangular
    operators, frozen, funcs, map_uq = _qtn_assets()
    signal = -np.asarray(average_nll, dtype=np.float64)
    standardized = (signal - signal.mean()) / signal.std()
    bandwidth = float(5 * np.average(bw_silverman(standardized)))
    grid = np.linspace(-3., 3., 128)
    state = funcs.generate_test_KME(bandwidth, "frozen_f10", 128, grid, standardized)
    qcm = funcs.threshold_complex_elements(vectorized_qcm_upper_triangular(operators, state))
    nullspace = canonical_nullspace_from_qcm(qcm, eigenvalue_threshold=1e-10, blas_threads=1)
    selected = select_canonical_hamiltonian_optimized(operators, nullspace.basis, state)
    _, modes, _ = selected_only_mean_first_order_modes(selected.hamiltonian, state, frozen, number_of_modes=8)
    ratio = map_uq(modes.T, sigma_kernel=bandwidth)
    remapped = np.column_stack([
        np.abs(interp1d(grid, ratio[:, mode], kind="linear", fill_value="extrapolate")(standardized))
        for mode in range(ratio.shape[1])])
    return remapped.mean(axis=1)


def _unpack(group):
    ordered = sorted(group, key=lambda r: int(r["branch_id"]))
    ids = [int(r["branch_id"]) for r in ordered]
    if len(ids) != 10 or len(set(ids)) != 10:
        raise ValueError("Expected ten distinct branches")
    answers = [canonical_answer(r["normalized_answer"]) for r in ordered]
    nll = np.asarray([r["mean_nll"] for r in ordered], dtype=float)
    if not np.isfinite(nll).all() or np.any(nll < 0):
        raise ValueError("Invalid full-response NLL")
    return ids, answers, nll, ordered


def _semantic(nli, question, answers):
    probs = np.asarray(nli(question, answers))
    if (probs.shape != (10, 10, 3) or not np.isfinite(probs).all()
            or np.any(probs < 0) or not np.allclose(probs.sum(-1), 1., atol=2e-4)):
        raise ValueError("Expected normalized directed NLI probabilities")
    labels = probs.argmax(-1)
    return strict_greedy_semantic_ids(labels), labels, probs


def response_scores(record, methods, nli, question):
    a_ids, a_answers, a_nll, _ = _unpack(record["feature_responses"])
    b_ids, answers, nll, records = _unpack(record["responses"])
    if set(a_ids) & set(b_ids):
        raise ValueError("F_A and F_B must be disjoint")
    out = {}
    if "sample_consistency" in methods:
        out["sample_consistency"] = 1 - max(Counter(answers).values()) / 10.
    if "sep_probe" in methods:
        ids, _, _ = _semantic(nli, question, a_answers)
        out["sep_entropy"] = semantic_entropy(ids, a_nll)
    if set(NLI_METHODS[1:]).intersection(methods):
        ids, labels, matrix = _semantic(nli, question, answers)
        if "semantic_entropy" in methods:
            out["semantic_entropy"] = semantic_entropy(ids, nll)
        if "kle" in methods:
            out["kle"] = weighted_heat_kle(labels)
        if "semantic_density" in methods:
            rows = [dict(branch_id=b, raw_model_avg_nll=v, canonical_answer=a)
                    for b, v, a in zip(b_ids, nll, answers)]
            out["semantic_density"] = semantic_density(rows, matrix)[0]
        if "semantic_renyi_qtn" in methods:
            seq = [r["sequence_nll"] for r in records]
            uq = response_uq(nll)
            for value in QTN_LAMBDAS:
                out[f"qtn_{value}"] = adjusted_semantic_renyi2(seq, uq, ids, value)[0]
    return out


def extract(node, methods, questions, nli=None):
    """No label file or reference answer enters feature computation."""
    n = len(node.rows)
    out = {}
    if "ln_nll" in methods:
        a = node.array("ln_nll", (n, 10))
        if not np.isfinite(a).all() or np.any(a < 0):
            raise ValueError("Invalid H64 NLL")
        out["ln_nll"] = np.mean(a, axis=1, dtype=np.float64)
    if {"eigenscore", "effective_rank"}.intersection(methods):
        x = node.array("states", (n, 10, 4, None))
        keep = masks(node.model, x.shape[-1])
        for key, func in [("eigenscore", eigenscore_official_cache_interface),
                          ("effective_rank", effective_rank_official)]:
            if key in methods:
                out[key] = np.array([func(row[:, -1, :][:, keep]) for row in x])
    if set(("sample_consistency", *NLI_METHODS)).intersection(methods):
        with Path(questions).open(encoding="utf-8-sig") as f:
            contexts = {r["source_key"]: context(r) for r in map(json.loads, f)
                        if r["task"] == node.dataset}
        with (node.path / "responses.jsonl").open(encoding="utf8") as f:
            rows = {}
            for record in map(json.loads, f):
                key = record["question"], record["position"]
                if key in rows:
                    raise ValueError("Duplicate response group")
                rows[key] = response_scores(record, methods, nli, contexts[key[0]])
        order = list(zip(node.rows.question, node.rows.position))
        if set(rows) != set(order):
            raise ValueError("Response groups and state rows differ")
        for col in rows[order[0]]:
            out[col] = np.asarray([rows[k][col] for k in order])
    return out
