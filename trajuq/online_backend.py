"""Local causal language model, branch observations and scorer for Appendix J."""
from functools import lru_cache
from importlib import import_module
from pathlib import Path

import numpy as np

from .appendix_online import DESIGNS
from .collection.broad_config import deterministic_branch_seed
from .collection.run_broad_prefix_continuations import _load_model, _set_seed
from .collection.task_adapters import get_task_adapter
from .probe import fit_probe


@lru_cache(maxsize=1)
def _checkpoint(path, dtype, device_map, attention):
    # Only the frozen checkpoint is shared. Each fold has a new probe and readouts.
    if not Path(path).is_dir():
        raise ValueError("Provide a local Hugging Face checkpoint directory")
    return _load_model(path, True, torch_dtype=dtype, device_map=device_map,
                       attn_implementation=attention)


def local_callable(name):
    module, attr = name.split(":", 1)
    fn = getattr(import_module(module), attr)
    if not callable(fn):
        raise ValueError(f"Expected an importable callable: {name}")
    return fn


class LocalGenerator:
    """Generate from token IDs without retaining per-step vocabulary scores."""
    def __init__(self, task, settings):
        import torch

        self.torch, self.task, self.settings = torch, task, settings
        self.marker = settings["marker"]
        if not isinstance(self.marker, str) or not self.marker:
            raise ValueError("Supply the answer boundary used by the prompt")
        self.generation = dict(settings["generation"])
        allowed = {"temperature", "top_p", "top_k", "repetition_penalty", "eos_token_id",
                   "min_p", "typical_p", "no_repeat_ngram_size"}
        if set(self.generation) - allowed:
            raise ValueError("Only sampling and EOS settings may override checkpoint defaults")
        self.grader = local_callable(settings["grader"]) if settings.get("grader") else None
        if task == "math500" and self.grader is None:
            raise ValueError("Supply the study's mathematical answer grader as module:callable")
        self.tokenizer, self.model, self.device = _checkpoint(
            str(Path(settings["checkpoint"]).resolve()), settings["dtype"],
            settings["device_map"], settings.get("attention", "sdpa"))
        eos = self.generation.get("eos_token_id", self.model.generation_config.eos_token_id)
        if eos is None:
            eos = self.tokenizer.eos_token_id
            self.generation["eos_token_id"] = eos
        self.stop_ids = set(eos) if isinstance(eos, (list, tuple)) else {eos}
        if not self.stop_ids or None in self.stop_ids:
            raise ValueError("Provide an EOS rule in the checkpoint or generation settings")

    def encode(self, prompt):
        return list(self.tokenizer(prompt, add_special_tokens=self.settings["add_special_tokens"]).input_ids)

    def decode(self, ids):
        return self.tokenizer.decode(ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)

    def generate(self, context, max_new_tokens, seed):
        torch = self.torch
        if not context or max_new_tokens <= 0:
            raise ValueError("Generation requires a context and a positive budget")
        inputs = torch.tensor([context], dtype=torch.long, device=self.device)
        _set_seed(seed)
        with torch.inference_mode():
            # A prefix or observation limit is a pause, not an instruction to
            # synthesize EOS at the segment boundary. Natural EOS still stops.
            raw = self.model.generate(
                input_ids=inputs, attention_mask=torch.ones_like(inputs), do_sample=True,
                num_beams=1, num_return_sequences=1, max_new_tokens=int(max_new_tokens),
                forced_eos_token_id=None,
                return_dict_in_generate=False, output_scores=False, output_hidden_states=False,
                pad_token_id=self.tokenizer.pad_token_id, **self.generation)
        ids = raw[0, len(context):].tolist()
        return ids, bool(ids and (ids[-1] in self.stop_ids or len(ids) < max_new_tokens))

    def observable(self, prefix, branch, horizon, *, finished=True):
        """A complete continuation needs an explicit boundary. A live window may precede it."""
        if not branch or self.marker in self.decode(prefix):
            return []
        # Offline collection and probe training supply complete continuations,
        # including length-capped ones. Only a live observation can omit the marker.
        text = self.decode(prefix + list(branch))
        markers = text.count(self.marker)
        if markers > 1 or (not markers and (finished or branch[-1] in self.stop_ids)):
            return []
        tokens = list(branch[:horizon])
        if tokens and tokens[-1] in self.stop_ids:
            tokens.pop()
        # In offline collection, a marker can start within the horizon and end
        # beyond it. Online inference receives only tokens already generated.
        if markers:
            before = text.split(self.marker, 1)[0]
            while tokens and not before.startswith(self.decode(prefix + tokens)):
                tokens.pop()
        return tokens if self.decode(tokens).strip() else []

    def states(self, context, tokens, depths):
        """Use only the caller's pre-answer tokens for the final-layer states."""
        torch = self.torch
        if not tokens:
            return None
        positions = [len(context) + min(h, len(tokens)) - 1 for h in depths]
        x = torch.tensor([context + tokens], dtype=torch.long, device=self.device)
        with torch.inference_mode():
            out = self.model(input_ids=x, output_hidden_states=True, use_cache=False, return_dict=True)
            return out.hidden_states[-1][0, positions].float().cpu().numpy()

    def correct(self, question, generated):
        text = self.decode(generated)
        gold = question["reference_answer"]
        if self.grader is not None:
            result = self.grader(text, gold)
            if not isinstance(result, (bool, np.bool_)):
                raise TypeError("The local grader must return a boolean")
            return bool(result)
        return get_task_adapter(self.task).is_correct(text, str(gold))


class OnlineBackend(LocalGenerator):
    """Train the branch probe on the designated scorer questions alone."""
    def prepare(self, fold, scorer_questions):
        spec = DESIGNS[self.task]
        cfg = self.settings
        count, seed = cfg["scorer_branches"], cfg["scorer_seed"]
        if type(count) is not int or count < 1 or type(seed) is not int:
            raise ValueError("Specify a positive scorer_branches and an integer scorer_seed")
        features, targets, weights = [], [], []
        for q in scorer_questions:
            if q["outer_fold"] == fold:
                raise ValueError("Test question supplied to the scorer")
            prompt = self.encode(q["prompt"])
            def stream(group, i):
                return deterministic_branch_seed(seed, self.task, q["question"], "scorer", group, i)
            prefix, done = self.generate(prompt, spec.prefix, stream("prefix", 0))
            if done or self.marker in self.decode(prefix):
                continue
            context = prompt + prefix
            sample = []
            for i in range(count):
                branch, _ = self.generate(context, spec.cap - len(prefix), stream("branch", i))
                tokens = self.observable(prefix, branch, spec.depths[-1])
                states = self.states(context, tokens, spec.depths)
                if states is not None:
                    sample.append((states[-1], int(not self.correct(q, prefix + branch))))
            for x, y in sample:
                features.append(x)
                targets.append(y)
                weights.append(1.0 / len(sample))
        if not features:
            raise ValueError("No valid pre-answer states in the scorer partition")
        self.probe = fit_probe(np.stack(features), np.asarray(targets), np.asarray(weights),
                               target_name="branch_failure")

    def _score(self, context, branch, depths, *, finished):
        prefix = context[-DESIGNS[self.task].prefix:]
        tokens = self.observable(prefix, branch, depths[-1], finished=finished)
        states = self.states(context, tokens, depths)
        if states is None:
            return None
        return self.probe.predict_probability(states)

    def score(self, context, branch, depths):
        return self._score(context, branch, depths, finished=False)

    def score_completed(self, context, branch, depths):
        return self._score(context, branch, depths, finished=True)


def build(task, settings):
    return OnlineBackend(task, settings)
