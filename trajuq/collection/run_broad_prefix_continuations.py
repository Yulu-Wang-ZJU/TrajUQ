"""Model loading and seeded sampling for scripts.collect."""
from __future__ import annotations

from pathlib import Path
from typing import Any
from unittest.mock import patch

from .broad_config import BroadValidationConfig


def _validate_selection_manifest(
    manifest: dict[str, Any],
    config: BroadValidationConfig,
    dataset: str,
) -> list[dict[str, Any]]:
    if manifest.get("dataset") != dataset:
        raise ValueError("selection manifest dataset does not match")
    questions = list(manifest.get("questions") or [])
    if len(questions) != config.questions_per_dataset:
        raise ValueError(
            "selection manifest must contain exactly "
            f"{config.questions_per_dataset} questions; got {len(questions)}"
        )
    split_counts = {name: 0 for name in config.split_sizes}
    source_keys: list[str] = []
    for row in questions:
        split = str(row.get("analysis_split", ""))
        if split not in split_counts:
            raise ValueError(f"unexpected analysis split in selection: {split!r}")
        split_counts[split] += 1
        source_key = str(row.get("source_key", "")).strip()
        if not source_key:
            raise ValueError("every selected question must have a source_key")
        source_keys.append(source_key)
    if split_counts != config.split_sizes:
        raise ValueError(
            f"selection split counts {split_counts} do not match "
            f"configured counts {config.split_sizes}"
        )
    if len(set(source_keys)) != len(source_keys):
        raise ValueError("selection manifest contains duplicate source_key values")
    return questions


def _set_seed(seed: int) -> None:
    import torch

    torch.manual_seed(int(seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(seed))


def _model_revision_kwargs(
    model_name: str,
    revision: str | None,
) -> dict[str, str]:
    if revision is None or Path(model_name).exists():
        return {}
    return {"revision": str(revision)}


def _gemma3_text_load_kwargs(model_config: Any) -> dict[str, Any]:
    text_config = getattr(model_config, "text_config", None)
    if text_config is None:
        raise ValueError("Gemma 3 multimodal config does not expose text_config")
    return {
        "config": text_config,
        "key_mapping": {
            r"^language_model\.model\.": "model.",
            r"^language_model\.lm_head\.": "lm_head.",
        },
        "output_loading_info": True,
    }


def _validate_gemma3_text_loading_info(loading_info: dict[str, Any]) -> None:
    missing_keys = sorted(str(key) for key in loading_info.get("missing_keys", []))
    mismatched_keys = sorted(
        str(key) for key in loading_info.get("mismatched_keys", [])
    )
    unexpected_text_keys = sorted(
        str(key)
        for key in loading_info.get("unexpected_keys", [])
        if not str(key).startswith((
            "vision_tower.",
            "multi_modal_projector.",
        ))
    )
    if missing_keys or mismatched_keys or unexpected_text_keys:
        raise RuntimeError(
            "Gemma 3 text-only checkpoint mapping failed: "
            f"missing_keys={missing_keys}, "
            f"mismatched_keys={mismatched_keys}, "
            f"unexpected_text_keys={unexpected_text_keys}"
        )


def _load_model(
    model_name: str,
    local_files_only: bool,
    torch_dtype: str = "float16",
    device_map: str = "single",
    attn_implementation: str = "sdpa",
    revision: str | None = None,
) -> tuple[Any, Any, Any]:
    import torch
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

    has_cuda = torch.cuda.is_available()
    requested_dtype = str(torch_dtype).lower().replace("torch.", "")
    dtype_aliases = {
        "float16": torch.float16,
        "fp16": torch.float16,
        "bfloat16": torch.bfloat16,
        "bf16": torch.bfloat16,
        "float32": torch.float32,
        "fp32": torch.float32,
    }
    if requested_dtype not in dtype_aliases:
        raise ValueError(f"unsupported torch dtype: {torch_dtype}")
    dtype = dtype_aliases[requested_dtype] if has_cuda else torch.float32
    revision_kwargs = _model_revision_kwargs(model_name, revision)
    model_config = AutoConfig.from_pretrained(
        model_name,
        local_files_only=local_files_only,
        trust_remote_code=False,
        **revision_kwargs,
    )
    tokenizer = AutoTokenizer.from_pretrained(
        model_name,
        local_files_only=local_files_only,
        trust_remote_code=False,
        **revision_kwargs,
    )
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    model_kwargs: dict[str, Any] = {
        "local_files_only": local_files_only,
        "trust_remote_code": False,
        "torch_dtype": dtype,
        "attn_implementation": attn_implementation,
        "low_cpu_mem_usage": True,
        **revision_kwargs,
    }
    model_type = str(getattr(model_config, "model_type", "")).lower()
    if model_type == "gemma3":
        from transformers import Gemma3ForCausalLM

        # The official 4B/12B VLM checkpoints store decoder tensors below
        # language_model.*, whereas Gemma3ForCausalLM expects model.*. Load
        # only the text config and map those checkpoint keys without ever
        # instantiating the vision tower.
        model_class = Gemma3ForCausalLM
        model_kwargs.update(_gemma3_text_load_kwargs(model_config))
    else:
        model_class = AutoModelForCausalLM
    resolved_device_map = str(device_map).lower()
    if has_cuda and resolved_device_map not in {"single", "none", "cuda", "cuda:0"}:
        model_kwargs["device_map"] = device_map
        loaded = model_class.from_pretrained(model_name, **model_kwargs)
        if model_type == "gemma3":
            model, loading_info = loaded
            _validate_gemma3_text_loading_info(loading_info)
        else:
            model = loaded
        device = model.get_input_embeddings().weight.device
    else:
        device = torch.device("cuda" if has_cuda else "cpu")
        loaded = model_class.from_pretrained(
            model_name,
            **model_kwargs,
        )
        if model_type == "gemma3":
            model, loading_info = loaded
            _validate_gemma3_text_loading_info(loading_info)
        else:
            model = loaded
        model = model.to(device)
    model.eval()
    return tokenizer, model, device


def _model_text_config(model: Any) -> Any:
    config = model.config
    return getattr(config, "text_config", None) or config


def _model_depth(model: Any) -> int:
    config = _model_text_config(model)
    depth = getattr(config, "num_hidden_layers", None)
    if depth is None:
        raise ValueError("loaded model does not expose a text-decoder depth")
    return int(depth)


def _generate(
    model: Any,
    tokenizer: Any,
    input_ids: Any,
    seed: int,
    temperature: float,
    top_p: float,
    max_new_tokens: int,
    include_raw_logits: bool = False,
    top_k: int | None = None,
    *,
    repetition_penalty: float,
    eos_token_id: int | list[int],
    pad_token_id: int,
) -> tuple[Any, tuple[Any, ...], tuple[Any, ...]]:
    import torch

    _set_seed(seed)
    generation_kwargs = {
        "input_ids": input_ids,
        "attention_mask": torch.ones_like(input_ids),
        "use_cache": True,
        "do_sample": True,
        "temperature": float(temperature),
        "top_p": float(top_p),
        "max_new_tokens": int(max_new_tokens),
        "min_new_tokens": 1,
        "pad_token_id": pad_token_id,
        "eos_token_id": eos_token_id,
        "repetition_penalty": float(repetition_penalty),
        "return_dict_in_generate": True,
        "output_scores": True,
        "output_logits": bool(include_raw_logits),
    }
    if top_k is not None:
        generation_kwargs["top_k"] = int(top_k)
    with torch.inference_mode():
        output = model.generate(**generation_kwargs)
    raw_logits = tuple(getattr(output, "logits", None) or ())
    if include_raw_logits and not raw_logits:
        raise RuntimeError(
            "transformers did not return raw generation logits; "
            "the frozen baseline cache cannot be constructed"
        )
    return output.sequences, tuple(output.scores), raw_logits


def _generate_batch(
    model: Any,
    tokenizer: Any,
    input_ids: Any,
    seeds: list[int],
    temperature: float,
    top_p: float,
    max_new_tokens: int,
    include_raw_logits: bool = False,
    top_k: int | None = None,
    *,
    repetition_penalty: float,
    eos_token_id: int | list[int],
    pad_token_id: int,
) -> list[tuple[Any, tuple[Any, ...], tuple[Any, ...]]]:
    """Generate independent seeded continuations for one shared prefix."""
    import torch

    if not seeds:
        return []
    if len(seeds) == 1:
        return [
            _generate(
                model,
                tokenizer,
                input_ids,
                seeds[0],
                temperature,
                top_p,
                max_new_tokens,
                include_raw_logits=include_raw_logits,
                top_k=top_k,
                repetition_penalty=repetition_penalty,
                eos_token_id=eos_token_id,
                pad_token_id=pad_token_id,
            )
        ]

    batch_size = len(seeds)
    batched_ids = input_ids.expand(batch_size, -1)
    generation_kwargs = {
        "input_ids": batched_ids,
        "attention_mask": torch.ones_like(batched_ids),
        "use_cache": True,
        "do_sample": True,
        "temperature": float(temperature),
        "top_p": float(top_p),
        "max_new_tokens": int(max_new_tokens),
        "min_new_tokens": 1,
        "pad_token_id": pad_token_id,
        "eos_token_id": eos_token_id,
        "repetition_penalty": float(repetition_penalty),
        "return_dict_in_generate": True,
        "output_scores": True,
        "output_logits": bool(include_raw_logits),
    }
    if top_k is not None:
        generation_kwargs["top_k"] = int(top_k)

    original_multinomial = torch.multinomial
    generators_by_device: dict[str, list[Any]] = {}

    def seeded_multinomial(
        probabilities: Any,
        num_samples: int,
        replacement: bool = False,
        *,
        generator: Any = None,
        out: Any = None,
    ) -> Any:
        is_generation_sample = (
            generator is None
            and out is None
            and int(num_samples) == 1
            and getattr(probabilities, "ndim", 0) == 2
            and int(probabilities.shape[0]) == batch_size
        )
        if not is_generation_sample:
            return original_multinomial(
                probabilities,
                num_samples,
                replacement,
                generator=generator,
                out=out,
            )
        device_key = str(probabilities.device)
        generators = generators_by_device.get(device_key)
        if generators is None:
            generators = [
                torch.Generator(device=probabilities.device).manual_seed(seed)
                for seed in seeds
            ]
            generators_by_device[device_key] = generators
        sampled = [
            original_multinomial(
                probabilities[row],
                num_samples,
                replacement,
                generator=generators[row],
            )
            for row in range(batch_size)
        ]
        return torch.stack(sampled, dim=0)

    _set_seed(seeds[0])
    with torch.inference_mode(), patch.object(
        torch,
        "multinomial",
        seeded_multinomial,
    ):
        output = model.generate(**generation_kwargs)
    scores = tuple(output.scores)
    raw_logits = tuple(getattr(output, "logits", None) or ())
    if include_raw_logits and not raw_logits:
        raise RuntimeError(
            "transformers did not return raw generation logits; "
            "the frozen baseline cache cannot be constructed"
        )

    eos_ids = (
        {int(value) for value in eos_token_id}
        if isinstance(eos_token_id, (list, tuple, set))
        else {int(eos_token_id)}
    )
    prefix_len = int(input_ids.shape[1])
    results: list[tuple[Any, tuple[Any, ...], tuple[Any, ...]]] = []
    for row in range(batch_size):
        generated = output.sequences[row, prefix_len:]
        continuation_len = int(generated.shape[0])
        for index, token_id in enumerate(generated.detach().cpu().tolist()):
            if int(token_id) in eos_ids:
                continuation_len = index + 1
                break
        full_ids = output.sequences[
            row : row + 1,
            : prefix_len + continuation_len,
        ]
        row_scores = tuple(
            step[row : row + 1] for step in scores[:continuation_len]
        )
        row_logits = tuple(
            step[row : row + 1] for step in raw_logits[:continuation_len]
        )
        results.append((full_ids, row_scores, row_logits))
    return results
