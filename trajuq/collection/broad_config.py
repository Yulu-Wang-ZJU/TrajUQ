from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class BroadValidationConfig:
    datasets: tuple[str, ...]
    questions_per_dataset: int
    split_sizes: dict[str, int]
    prefix_fractions: tuple[float, ...]
    feature_continuations: int
    label_continuations: int
    horizons: tuple[int, ...]
    layer_ids: tuple[int, ...]
    base_seed: int

    @property
    def total_continuations(self) -> int:
        return (
            len(self.datasets)
            * self.questions_per_dataset
            * len(self.prefix_fractions)
            * (self.feature_continuations + self.label_continuations)
        )

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> "BroadValidationConfig":
        split_sizes = {
            str(key): int(count)
            for key, count in value["split_sizes"].items()
        }
        questions = int(value["questions_per_dataset"])
        if sum(split_sizes.values()) != questions:
            raise ValueError("split sizes must equal questions_per_dataset")

        prefixes = tuple(float(item) for item in value["prefix_fractions"])
        if not prefixes or any(not 0.0 < item < 1.0 for item in prefixes):
            raise ValueError("prefix fractions must lie in (0, 1)")
        if tuple(sorted(set(prefixes))) != prefixes:
            raise ValueError("prefix fractions must be unique and increasing")

        horizons = tuple(int(item) for item in value["horizons"])
        layers = tuple(int(item) for item in value["layer_ids"])
        if not horizons or min(horizons) < 0:
            raise ValueError("horizons must be non-negative")
        if not layers or min(layers) < 0:
            raise ValueError("layer ids must be non-negative")

        feature_count = int(value["feature_continuations"])
        label_count = int(value["label_continuations"])
        if feature_count < 1 or label_count < 1:
            raise ValueError("continuation counts must be positive")

        return cls(
            datasets=tuple(str(item) for item in value["datasets"]),
            questions_per_dataset=questions,
            split_sizes=split_sizes,
            prefix_fractions=prefixes,
            feature_continuations=feature_count,
            label_continuations=label_count,
            horizons=horizons,
            layer_ids=layers,
            base_seed=int(value["base_seed"]),
        )


def deterministic_branch_seed(
    base_seed: int,
    dataset: str,
    source_key: str,
    prefix_name: str,
    branch_group: str,
    branch_id: int,
) -> int:
    payload = (
        f"{int(base_seed)}|{dataset}|{source_key}|{prefix_name}|"
        f"{branch_group}|{int(branch_id)}"
    ).encode("utf-8")
    digest = hashlib.sha256(payload).digest()
    return int.from_bytes(digest[:8], "big") % (2**31 - 1)
