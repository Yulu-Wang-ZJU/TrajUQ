from __future__ import annotations

import json
import re
import string
from dataclasses import dataclass
from typing import Callable


_ANSWER_DECLARATION = re.compile(
    r"(?:final|correct)\s+answer\s*(?:is\s*)?:\s*"
    r"(.*?)(?=\s+(?:final|correct)\s+answer\s*(?:is\s*)?:|\r?\n|$)",
    flags=re.IGNORECASE,
)


@dataclass(frozen=True)
class PredictionParse:
    normalized_answer: str | None
    parse_source: str
    format_valid: bool
    declaration_count: int
    selected_declaration_index: int | None
    answer_start_char: int | None
    answer_end_char: int | None


def _declared_answer_segments(text: str) -> list[str]:
    """Return answer declarations in generation order, without trailing prose."""
    value = str(text)
    segments = [match.strip() for match in _ANSWER_DECLARATION.findall(value)]
    return segments


def _answer_tail(text: str) -> str:
    value = str(text)
    declared = _declared_answer_segments(value)
    if declared:
        return declared[-1]
    return value.strip()


def _normalize_declared(
    text: str,
    normalizer: Callable[[str], str | None],
) -> str | None:
    for segment in reversed(_declared_answer_segments(text)):
        normalized = normalizer(segment)
        if normalized is not None:
            return normalized
    return None


def _normalize_option_segment(text: str) -> str | None:
    value = str(text).upper()
    match = re.match(
        r"^\s*(?:OPTION\s+)?[<(\[]?\s*([A-J])\b\s*[>)\]]?",
        value,
    )
    if match is None:
        return None
    # Reject placeholders/ranges such as <A-J> and malformed H-J answers.
    if re.match(r"^\s*-\s*[A-J]\b", value[match.end() :]):
        return None
    return match.group(1)


def _normalize_yes_no_segment(text: str) -> str | None:
    value = str(text).lower()
    match = re.match(
        r"^\s*[<(\[]?\s*(yes|no|true|false)\b\s*[>)\]]?",
        value,
    )
    if match is None or re.match(r"^\s*/", value[match.end() :]):
        return None
    return "yes" if match.group(1) in {"yes", "true"} else "no"


def _normalize_option_letter(text: str) -> str | None:
    tail = _answer_tail(text).upper()
    marked = re.match(r"\s*[\(\[]?([A-J])[\)\].,:;\s]*$", tail)
    if marked:
        return marked.group(1)
    matches = re.findall(r"\b([A-J])\b", tail)
    return matches[-1] if matches else None


def _normalize_yes_no(text: str) -> str | None:
    tail = _answer_tail(text).strip().lower()
    if tail in {"yes", "true"}:
        return "yes"
    if tail in {"no", "false"}:
        return "no"
    marked = re.match(r"\s*(yes|no|true|false)[\).,:;\s]*$", tail)
    if marked:
        value = marked.group(1)
        return "yes" if value in {"yes", "true"} else "no"
    matches = re.findall(r"\b(yes|no|true|false)\b", tail)
    if not matches:
        return None
    value = matches[-1]
    return "yes" if value in {"yes", "true"} else "no"


def _normalize_short_answer(text: str) -> str | None:
    value = _answer_tail(text).lower().strip()
    if not value:
        return None
    value = value.translate(str.maketrans("", "", string.punctuation))
    value = re.sub(r"\b(a|an|the)\b", " ", value)
    value = " ".join(value.split())
    return value or None


def _last_nonempty_line(text: str) -> tuple[str, int, int] | None:
    value = str(text)
    matches = list(re.finditer(r"(?m)^[^\r\n]*\S[^\r\n]*(?=\r?$)", value))
    if not matches:
        return None
    match = matches[-1]
    return match.group(0).strip(), int(match.start()), int(match.end())


def _normalize_terminal_option(text: str) -> str | None:
    value = str(text).strip().upper()
    match = re.fullmatch(
        r"(?:OPTION\s+)?[<(\[]?\s*([A-J])\s*[>)\]]?[\s.]*",
        value,
    )
    return match.group(1) if match is not None else None


def _normalize_terminal_yes_no(text: str) -> str | None:
    value = str(text).strip().lower()
    match = re.fullmatch(
        r"[<(\[]?\s*(yes|no|true|false)\s*[>)\]]?[\s.]*",
        value,
    )
    if match is None:
        return None
    return "yes" if match.group(1) in {"yes", "true"} else "no"


def _trivia_is_correct(prediction: str, gold: str) -> bool:
    predicted = _normalize_declared(prediction, _normalize_short_answer)
    if predicted is None:
        final_line = _last_nonempty_line(prediction)
        predicted = (
            _normalize_short_answer(final_line[0])
            if final_line is not None
            else None
        )
    if predicted is None:
        return False
    try:
        decoded = json.loads(gold)
    except (TypeError, json.JSONDecodeError):
        decoded = [gold]
    aliases = decoded if isinstance(decoded, list) else [decoded]
    expected = {
        value
        for value in (_normalize_short_answer(str(alias)) for alias in aliases)
        if value is not None
    }
    return predicted in expected


def _mmlu_pro_prompt(question: str, context: str | None = None) -> str:
    if context is None:
        raise ValueError("MMLU-Pro requires serialized answer options")
    options = json.loads(context)
    if not isinstance(options, list) or not 2 <= len(options) <= 10:
        raise ValueError("MMLU-Pro options must be a JSON list of 2-10 items")
    rendered = "\n".join(
        f"{chr(ord('A') + index)}. {option}"
        for index, option in enumerate(options)
    )
    return (
        "Answer the multiple-choice question using concise reasoning.\n"
        "The last line must be exactly: Final Answer: <A-J>\n\n"
        f"Question:\n{question}\n\nOptions:\n{rendered}\n"
    )


def _strategyqa_prompt(question: str, context: str | None = None) -> str:
    del context
    return (
        "Answer the yes/no question using concise multi-hop reasoning.\n"
        "The last line must be exactly: Final Answer: <yes/no>\n\n"
        f"Question:\n{question}\n"
    )


def _triviaqa_prompt(question: str, context: str | None = None) -> str:
    del context
    return (
        "Answer the trivia question using concise reasoning.\n"
        "Give only a short entity or phrase on the final line.\n"
        "The last line must be exactly: Final Answer: <short answer>\n\n"
        f"Question:\n{question}\n"
    )


@dataclass(frozen=True)
class TaskAdapter:
    name: str
    build_prompt_fn: Callable[[str, str | None], str]
    normalize_answer_fn: Callable[[str], str | None]
    correctness_fn: Callable[[str, str], bool] | None = None
    declaration_segment_normalizer_fn: Callable[[str], str | None] | None = None
    fallback_prediction_fn: Callable[[str], str | None] | None = None

    def build_prompt(
        self,
        question: str,
        context: str | None = None,
    ) -> str:
        return self.build_prompt_fn(question, context)

    def normalize_answer(self, text: str) -> str | None:
        return self.normalize_answer_fn(text)

    def normalize_prediction(self, text: str) -> str | None:
        return self.parse_prediction(text).normalized_answer

    def parse_prediction(self, text: str) -> PredictionParse:
        value = str(text)
        matches = list(_ANSWER_DECLARATION.finditer(value))
        segment_normalizer = (
            self.declaration_segment_normalizer_fn
            or self.normalize_answer_fn
        )
        for declaration_index in range(len(matches) - 1, -1, -1):
            match = matches[declaration_index]
            normalized = segment_normalizer(match.group(1).strip())
            if normalized is None:
                continue
            declaration_text = match.group(0).lstrip().lower()
            trailing_text = value[match.end() :].strip()
            return PredictionParse(
                normalized_answer=normalized,
                parse_source="last_valid_declaration",
                format_valid=(
                    declaration_text.startswith("final")
                    and not trailing_text
                ),
                declaration_count=len(matches),
                selected_declaration_index=declaration_index,
                answer_start_char=int(match.start(1)),
                answer_end_char=int(match.end(1)),
            )

        final_line = _last_nonempty_line(value)
        fallback = self.fallback_prediction_fn
        if final_line is not None and fallback is not None:
            normalized = fallback(final_line[0])
            if normalized is not None:
                return PredictionParse(
                    normalized_answer=normalized,
                    parse_source="terminal_line_fallback",
                    format_valid=False,
                    declaration_count=len(matches),
                    selected_declaration_index=None,
                    answer_start_char=final_line[1],
                    answer_end_char=final_line[2],
                )
        return PredictionParse(
            normalized_answer=None,
            parse_source="unparsed",
            format_valid=False,
            declaration_count=len(matches),
            selected_declaration_index=None,
            answer_start_char=None,
            answer_end_char=None,
        )

    def is_correct(self, prediction: str, gold: str) -> bool:
        if self.correctness_fn is not None:
            return bool(self.correctness_fn(prediction, gold))
        predicted = self.normalize_prediction(prediction)
        expected = self.normalize_answer(gold)
        return predicted is not None and predicted == expected


_ADAPTERS = {
    "mmlu_pro": TaskAdapter(
        "mmlu_pro",
        _mmlu_pro_prompt,
        _normalize_option_letter,
        declaration_segment_normalizer_fn=_normalize_option_segment,
        fallback_prediction_fn=_normalize_terminal_option,
    ),
    "strategyqa": TaskAdapter(
        "strategyqa",
        _strategyqa_prompt,
        _normalize_yes_no,
        declaration_segment_normalizer_fn=_normalize_yes_no_segment,
        fallback_prediction_fn=_normalize_terminal_yes_no,
    ),
    "triviaqa": TaskAdapter(
        "triviaqa",
        _triviaqa_prompt,
        _normalize_short_answer,
        correctness_fn=_trivia_is_correct,
        declaration_segment_normalizer_fn=_normalize_short_answer,
        fallback_prediction_fn=_normalize_short_answer,
    ),
}


def get_task_adapter(name: str) -> TaskAdapter:
    try:
        return _ADAPTERS[str(name)]
    except KeyError as error:
        raise ValueError(f"unsupported task adapter: {name}") from error
