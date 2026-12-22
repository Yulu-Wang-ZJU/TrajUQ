"""Generation backends. Both expose original token IDs and causal hidden states."""
from __future__ import annotations

import numpy as np

from .run_broad_prefix_continuations import _generate_batch, _load_model, _model_depth
from .horizon_aligned_likelihood import cumulative_horizon_nll


class HuggingFaceEngine:
    def __init__(self, config, task, local_files_only, checkpoint=None):
        import torch
        runtime = config["runtime"]
        self.torch = torch
        self.tokenizer, self.model, self.device = _load_model(
            checkpoint or config["model_name"], local_files_only,
            torch_dtype=runtime["torch_dtype"],
            device_map=runtime.get("device_map", "single"),
            attn_implementation=runtime.get("attn_implementation", "sdpa"),
            revision=config["model_revision"],
        )
        self.layer = int(config["layer_ids"][-1])
        if self.layer != _model_depth(self.model):
            raise ValueError("Configured last layer and loaded checkpoint disagree")
        # Resolve stop IDs once for both model.generate and per-row trimming.
        eos = config.get("eos_token_id", self.model.generation_config.eos_token_id)
        source = "collection_config" if "eos_token_id" in config else "checkpoint_generation_config"
        if eos is None:
            eos, source = self.tokenizer.eos_token_id, "tokenizer"
        pad = config.get("pad_token_id", self.tokenizer.eos_token_id)
        if eos is None or eos == [] or pad is None:
            raise ValueError("The QA generation policy needs EOS and padding IDs")
        self.generation = dict(
            temperature=config["temperature"], top_p=config["top_p"],
            max_new_tokens=config["max_new_tokens"][task], top_k=config["top_k"],
            repetition_penalty=config["repetition_penalty"], eos_token_id=eos, pad_token_id=pad,
        )
        self.generation_rules = dict(
            **self.generation, min_new_tokens=1, eos_source=source,
            pad_source="collection_config" if "pad_token_id" in config else "tokenizer_eos",
        )
        self.batch_size = int(runtime.get("generation_batch_size", 1))
        if self.batch_size < 1:
            raise ValueError("generation_batch_size must be positive")

    def tensor(self, ids):
        return self.torch.tensor([ids], dtype=self.torch.long, device=self.device)

    def encode(self, prompt):
        return self.tokenizer(prompt).input_ids

    def decode(self, ids):
        return self.tokenizer.decode(ids, skip_special_tokens=True,
                                     clean_up_tokenization_spaces=False)

    def sample(self, prefix, seed, likelihood=False):
        return next(self.samples(prefix, [seed], likelihood))

    def samples(self, prefix, seeds, likelihood):
        for sample, _ in self.samples_with_entropy(prefix, seeds, likelihood, ()):
            yield sample

    def samples_with_entropy(self, prefix, seeds, likelihood, entropy_ids):
        """Return the usual samples and optional full-continuation GUARD scores."""
        tensor = self.tensor(prefix)
        for first in range(0, len(seeds), self.batch_size):
            group = seeds[first:first + self.batch_size]
            batch = _generate_batch(self.model, self.tokenizer, tensor, group,
                                    include_raw_logits=likelihood, **self.generation)
            # Release the vocabulary-sized tensors before extracting states.
            generated = [self._summarize_with_entropy(
                item, len(prefix), likelihood, first + i in entropy_ids
            ) for i, item in enumerate(batch)]
            del batch
            yield from generated

    def _summarize_with_entropy(self, item, prefix_len, likelihood, include_entropy):
        full, scores, logits = item
        sample = self._summarize(full[0, prefix_len:], logits, likelihood)
        if not include_entropy:
            return sample, None

        # Generation scores include the sampling processors. Raw token NLLs
        # cannot recover this entropy. Stop at the first EOS, before any padding.
        ids = sample[0]
        eos = self.generation["eos_token_id"]
        stops = set(eos) if isinstance(eos, (tuple, list, set)) else {eos}
        length = next((i + 1 for i, token in enumerate(ids) if token in stops), len(ids))
        if not length or len(scores) < length:
            raise RuntimeError("Missing processed generation scores for GUARD selection")
        torch = self.torch
        with torch.inference_mode():
            entropies = [torch.special.entr(step[0].float().softmax(dim=-1)).sum()
                         for step in scores[:length]]
            mean = torch.stack(entropies).mean().item()
        if not np.isfinite(mean):
            raise ValueError("Nonfinite token entropy in candidate pool")
        return sample, mean

    def _summarize(self, generated, logits, likelihood):
        torch = self.torch
        ids = generated.tolist()
        if not likelihood:
            return ids, None, None
        if not ids or len(logits) != len(ids):
            raise RuntimeError("Missing token logits from feature generation")
        # Raw logits, before temperature or top-p. Average over the actual tokens.
        nll = []
        for i, step in enumerate(logits):
            row = step[0].float()
            nll.append(torch.logsumexp(row, dim=-1) - row[ids[i]])
        loss = torch.stack(nll).cpu().numpy()
        return ids, float(np.mean(loss, dtype=np.float64)), cumulative_horizon_nll(loss)[64]

    def states(self, ids, positions):
        with self.torch.inference_mode():
            output = self.model(input_ids=self.tensor(ids), output_hidden_states=True,
                                use_cache=False)
            return output.hidden_states[self.layer][0, positions].float().cpu().numpy()


class SmokeEngine:
    """Offline plumbing fixture. No model weights, gold answers or recorded results."""
    def __init__(self):
        self.frequencies = np.random.default_rng(35).uniform(0.001, 0.5, size=48)

    @staticmethod
    def encode(text):
        return list(map(ord, text))

    @staticmethod
    def decode(ids):
        return "".join(map(chr, ids))

    def samples(self, prefix, seeds, likelihood):
        for seed in seeds:
            yield self.sample(prefix, seed, likelihood)

    def sample(self, prefix, seed, likelihood=False):
        rng = np.random.default_rng(seed)
        words = rng.choice(["red", "blue", "green", "a", "tree", "four"], size=rng.integers(3, 21))
        text = " ".join(words) + "\nFinal Answer: " + rng.choice(["yes", "no"])
        ids = self.encode(text)
        if not likelihood:
            return ids, None, None
        loss = rng.uniform(0.2, 1.7, size=len(ids))
        return ids, float(loss.mean()), cumulative_horizon_nll(loss)[64]

    def states(self, ids, positions):
        # Each position sees only its own causal prefix.
        tokens = np.asarray(ids, dtype=np.float64)
        history = np.cumsum(tokens * np.arange(1, len(tokens) + 1))[positions]
        return np.sin(history[:, None] * self.frequencies).astype(np.float32)
