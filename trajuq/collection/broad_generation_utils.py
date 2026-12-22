from __future__ import annotations

import hashlib
from typing import Any

import numpy as np


def _prefix_length(prompt_len: int, generated_len: int, fraction: float) -> int:
    generated_prefix = max(1, int(round(generated_len * float(fraction))))
    return prompt_len + generated_prefix


def build_prefix_records(
    prompt_ids: list[int],
    anchor_ids: list[int],
    fractions: list[float],
    *, preanswer_length: int | None = None,
) -> list[dict[str, Any]]:
    if anchor_ids[: len(prompt_ids)] != prompt_ids:
        raise ValueError("anchor ids must begin with exact prompt ids")
    generated_len = len(anchor_ids) - len(prompt_ids)
    if generated_len < 1:
        raise ValueError("anchor must contain generated tokens")

    if preanswer_length is not None and not 1 <= preanswer_length <= generated_len:
        raise ValueError("Invalid anchor reasoning length")
    records: list[dict[str, Any]] = []
    for fraction in fractions:
        if not 0.0 < float(fraction) < 1.0:
            raise ValueError("prefix fraction must lie in (0, 1)")
        prefix_len = _prefix_length(
            len(prompt_ids),
            generated_len,
            float(fraction),
        )
        # The site fraction refers to the full generated anchor (Appendix B.1).
        # Only the usable token IDs may enter the continuation context.
        if preanswer_length is not None:
            prefix_len = min(prefix_len, len(prompt_ids) + preanswer_length)
        prefix_ids = [int(value) for value in anchor_ids[:prefix_len]]
        payload = ",".join(str(value) for value in prefix_ids).encode("ascii")
        records.append(
            {
                "prefix_name": f"P{int(round(float(fraction) * 100)):03d}",
                "prefix_fraction": float(fraction),
                "prefix_len": prefix_len,
                "prefix_token_ids": prefix_ids,
                "prefix_hash": hashlib.sha256(payload).hexdigest(),
            }
        )
    return records


def multi_horizon_positions(
    prefix_len: int,
    sequence_len: int,
    horizons: list[int],
) -> dict[int, dict[str, int | bool]]:
    if prefix_len < 1 or sequence_len < prefix_len:
        raise ValueError("invalid prefix or sequence length")
    available = sequence_len - prefix_len
    result: dict[int, dict[str, int | bool]] = {}
    for horizon in horizons:
        horizon = int(horizon)
        if horizon < 0:
            raise ValueError("horizons must be non-negative")
        if horizon == 0:
            used = 0
            position = prefix_len - 1
            censored = False
        else:
            used = min(horizon, available)
            position = prefix_len + used - 1 if used > 0 else prefix_len - 1
            censored = used < horizon
        result[horizon] = {
            "position": int(position),
            "used": int(used),
            "censored": bool(censored),
        }
    return result


def _to_numpy(state: object) -> np.ndarray:
    if hasattr(state, "detach"):
        state = state.detach().float().cpu().numpy()
    return np.asarray(state)


def hidden_grid_storage_array(grid: object) -> np.ndarray:
    """Use float16 only when it can represent the full finite value range."""
    values = np.asarray(grid)
    if not np.issubdtype(values.dtype, np.floating):
        raise ValueError("hidden grid must have a floating-point dtype")
    if values.size < 1 or not np.isfinite(values).all():
        raise ValueError("hidden grid must be non-empty and finite")
    storage_dtype = (
        np.float16
        if float(np.max(np.abs(values))) <= float(np.finfo(np.float16).max)
        else np.float32
    )
    stored = values.astype(storage_dtype)
    if not np.isfinite(stored).all():
        raise ValueError("hidden grid became non-finite during storage conversion")
    return stored


def extract_horizon_layer_grid(
    hidden_states: list[object] | tuple[object, ...],
    prefix_len: int,
    sequence_len: int,
    horizons: list[int],
    layer_ids: list[int],
) -> tuple[np.ndarray, list[dict[str, int | bool]]]:
    positions = multi_horizon_positions(prefix_len, sequence_len, horizons)
    grid: list[np.ndarray] = []
    metadata: list[dict[str, int | bool]] = []
    for horizon in horizons:
        item = positions[int(horizon)]
        position = int(item["position"])
        layer_vectors: list[np.ndarray] = []
        for layer_id in layer_ids:
            if not 0 <= int(layer_id) < len(hidden_states):
                raise ValueError(f"layer {layer_id} out of range")
            values = _to_numpy(hidden_states[int(layer_id)])
            if values.ndim != 3 or position >= values.shape[1]:
                raise ValueError("hidden-state shape does not cover horizon")
            layer_vectors.append(
                np.asarray(values[0, position], dtype=np.float32)
            )
        grid.append(np.stack(layer_vectors, axis=0))
        metadata.append({"horizon": int(horizon), **item})
    return np.stack(grid, axis=0), metadata
