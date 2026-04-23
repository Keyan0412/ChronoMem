from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Dict, Sequence

from chronomem.constructor.clients.llm_client import JSONLLM
from chronomem.constructor.config import PipelineConfig
from chronomem.constructor.core.schemas import CandidateBoundary, TransitionDecision, Utterance
from chronomem.constructor.prompts import BOUNDARY_VALIDATION_PROMPT


class BaseTransitionJudge(ABC):
    @abstractmethod
    def judge(
        self,
        left_segment: Sequence[Utterance],
        right_context: Sequence[Utterance],
        candidate: CandidateBoundary,
    ) -> TransitionDecision:
        raise NotImplementedError


class LLMTransitionJudge(BaseTransitionJudge):
    def __init__(self, llm: JSONLLM, config: PipelineConfig) -> None:
        self.llm = llm
        self.config = config

    def judge(
        self,
        left_segment: Sequence[Utterance],
        right_context: Sequence[Utterance],
        candidate: CandidateBoundary,
    ) -> TransitionDecision:
        system_prompt = BOUNDARY_VALIDATION_PROMPT
        user_prompt = (
            f"Candidate boundary: {candidate.to_dict()}\n"
            f"Left segment:\n{_format_utterances(left_segment)}\n\n"
            f"Right context:\n{_format_utterances(right_context)}\n\n"
            "Decide whether the boundary cleanly starts a new memory episode."
        )
        obj = self.llm.complete_json(system_prompt, user_prompt)
        should_split = _coerce_bool(obj.get("should_split"), default=False)
        transition = "shift_new_topic" if should_split else "continue_same_topic"
        confidence = float(obj.get("confidence", 0.6))
        reasoning = obj.get("reasoning", "")
        return TransitionDecision(
            transition=transition,
            confidence=confidence,
            should_split=should_split,
            reasoning=reasoning,
        )


def _format_utterances(utterances: Sequence[Utterance]) -> str:
    return "\n".join(f"[{utterance.turn_id}] {utterance.speaker}: {utterance.text}" for utterance in utterances)


def _coerce_bool(value: object, default: bool) -> bool:
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        normalized = value.strip().lower()
        if normalized in {"true", "1", "yes"}:
            return True
        if normalized in {"false", "0", "no"}:
            return False
    return bool(value)
