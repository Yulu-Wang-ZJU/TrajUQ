"""Boundary and accounting checks using a scripted token interface only."""
import unittest

from trajuq.appendix_online import Attempt, risks
from trajuq.online_backend import LocalGenerator


class CharacterTokens(LocalGenerator):
    def __init__(self):
        self.marker = "Final Answer:"
        self.stop_ids = {0}

    def decode(self, ids):
        return "".join(chr(i) for i in ids if i not in self.stop_ids)


class BoundaryTests(unittest.TestCase):
    def test_complete_and_unfinished_windows(self):
        backend = CharacterTokens()
        prefix = list(map(ord, "Reasoning "))
        answer = list(map(ord, "yes"))
        self.assertEqual(backend.observable(prefix, answer + [0], 16), [])
        self.assertEqual(backend.observable(prefix, answer, 16), [])
        window = list(map(ord, "still thinking.."))
        self.assertEqual(backend.observable(prefix, window, 16, finished=False), window)
        self.assertEqual(backend.observable(prefix, window + [0], 16, finished=False), [])

    def test_complete_branch_checks_marker_before_capping_depth(self):
        backend = CharacterTokens()
        reasoning = list(map(ord, "work "))
        answer = list(map(ord, "Final Answer: yes"))
        self.assertEqual(backend.observable([], reasoning + answer, 8), reasoning)
        self.assertEqual(backend.observable([], answer, 16), [])
        self.assertEqual(backend.observable([], reasoning + answer + answer, 16), [])

    def test_old_adapter_never_receives_terminal_branch_as_live_input(self):
        class Adapter:
            def __init__(self):
                self.draws = iter([([1] * 16, False), ([2, 0], True), ([3] * 16, False)])
                self.scored = []

            def encode(self, prompt):
                return [9]

            def generate(self, context, limit, seed):
                return next(self.draws)

            def score(self, context, branch, depths):
                self.scored.append(branch)
                return [0.5, 0.5]

            def correct(self, question, generated):
                return generated == [1] * 16 + [2, 0]

        backend = Adapter()
        run = Attempt(backend, "strategyqa", {"question": "id", "prompt": "prompt"}, 0)
        self.assertEqual(risks(run, {"M": None, "T": None}), {"M": None, "T": None})
        self.assertEqual(backend.scored, [[3] * 16])
        self.assertEqual(run.observations["current_status"], "completed_unscored")
        result = run.finish(False)
        self.assertEqual(result["correct"], 1)
        self.assertEqual(result["tokens"], 16 + 2 + 16)
        self.assertEqual(result["continuation_tokens"], 0)
        self.assertFalse(result["restarted"])
