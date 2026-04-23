from __future__ import annotations

import json
import os
import time
from importlib.resources import files
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

from chronomem.constructor.clients.llm_client import JSONLLM, OpenAIJSONLLM
from chronomem.constructor.config import PipelineConfig
from chronomem.constructor.core.schemas import CandidateBoundary, Segment, Utterance
from chronomem.constructor.modules.candidate_generator import CandidateBoundaryGenerator
from chronomem.constructor.modules.memory_builder import LLMMemoryBuilder
from chronomem.constructor.modules.segment_state import infer_segment_state
from chronomem.constructor.modules.transition_judge import LLMTransitionJudge


class DialogueMemoryConstructor:
    def __init__(
        self,
        llm: JSONLLM,
        config: PipelineConfig | None = None,
        candidate_llm: JSONLLM | None = None,
        transition_llm: JSONLLM | None = None,
        memory_llm: JSONLLM | None = None,
    ) -> None:
        self.config = config or PipelineConfig()
        self.candidate_generator = CandidateBoundaryGenerator(candidate_llm or llm, self.config)
        self.transition_judge = LLMTransitionJudge(transition_llm or llm, self.config)
        self.memory_builder = LLMMemoryBuilder(memory_llm or llm, self.config)

    @classmethod
    def from_openai(
        cls,
        model: str,
        api_key: str | None = None,
        base_url: str | None = None,
        config: PipelineConfig | None = None,
        candidate_model: str | None = None,
        transition_model: str | None = None,
        memory_model: str | None = None,
    ) -> "DialogueMemoryConstructor":
        resolved_api_key = api_key or os.getenv("OPENAI_API_KEY")
        if not resolved_api_key:
            raise RuntimeError("OPENAI_API_KEY is not set")
        resolved_base_url = base_url if base_url is not None else os.getenv("OPENAI_BASE_URL")
        effective_config = config or PipelineConfig()

        default_llm = OpenAIJSONLLM(
            api_key=resolved_api_key,
            model=model,
            base_url=resolved_base_url,
        )
        candidate_llm: JSONLLM | None = None
        transition_llm: JSONLLM | None = None
        memory_llm: JSONLLM | None = None

        if candidate_model and candidate_model != model:
            candidate_llm = OpenAIJSONLLM(
                api_key=resolved_api_key,
                model=candidate_model,
                base_url=resolved_base_url,
            )
        if transition_model and transition_model != model:
            transition_llm = OpenAIJSONLLM(
                api_key=resolved_api_key,
                model=transition_model,
                base_url=resolved_base_url,
            )
        if memory_model and memory_model != model:
            memory_llm = OpenAIJSONLLM(
                api_key=resolved_api_key,
                model=memory_model,
                base_url=resolved_base_url,
            )
        return cls(
            llm=default_llm,
            config=effective_config,
            candidate_llm=candidate_llm,
            transition_llm=transition_llm,
            memory_llm=memory_llm,
        )

    @classmethod
    def from_env(
        cls,
        model: str | None = None,
        config: PipelineConfig | None = None,
    ) -> "DialogueMemoryConstructor":
        resolved_model = model or os.getenv("OPENAI_MODEL", "qwen3.5-plus")
        candidate_model = os.getenv("OPENAI_MODEL_CANDIDATE", resolved_model)
        transition_model = os.getenv("OPENAI_MODEL_TRANSITION", resolved_model)
        memory_model = os.getenv("OPENAI_MODEL_MEMORY", resolved_model)
        return cls.from_openai(
            model=resolved_model,
            config=config,
            candidate_model=candidate_model,
            transition_model=transition_model,
            memory_model=memory_model,
        )

    def run(
        self,
        utterances: Sequence[Utterance],
        dialogue_id: str | None = None,
    ) -> Dict[str, object]:
        print("[pipeline] Starting pipeline run")
        print(f"[pipeline] Input utterances: {len(utterances)}")
        if dialogue_id:
            print(f"[pipeline] Dialogue id: {dialogue_id}")

        print("[pipeline] Stage 1/3: selecting candidate boundaries")
        started = time.perf_counter()
        candidates = self.candidate_generator.generate(utterances)
        candidate_selection_seconds = time.perf_counter() - started
        print(f"[pipeline] Stage 1/3 done in {candidate_selection_seconds:.2f}s")
        print(f"[pipeline] Candidate boundaries kept: {len(candidates)}")

        print("[pipeline] Stage 2/3: validating boundaries and segmenting dialogue")
        started = time.perf_counter()
        segments, decisions = self._segment(utterances, candidates)
        raw_segment_count = len(segments)
        segments = self._cleanup_merge(segments)
        segmentation_seconds = time.perf_counter() - started
        print(f"[pipeline] Stage 2/3 done in {segmentation_seconds:.2f}s")
        print(f"[pipeline] Segments before cleanup: {raw_segment_count}")
        print(f"[pipeline] Segments after cleanup: {len(segments)}")

        print("[pipeline] Stage 3/3: building episodic memories")
        started = time.perf_counter()
        episodes = self.memory_builder.build(segments, dialogue_id=dialogue_id)
        memory_building_seconds = time.perf_counter() - started
        print(f"[pipeline] Stage 3/3 done in {memory_building_seconds:.2f}s")
        print(f"[pipeline] Episodes built: {len(episodes)}")
        print("[pipeline] Pipeline run complete")

        return {
            "dialogue_id": dialogue_id,
            "candidates": [c.to_dict() for c in candidates],
            "local_states": [],
            "decisions": [x for x in decisions],
            "segments": [s.to_dict() for s in segments],
            "episodes": [e.to_dict() for e in episodes],
            "timing": {
                "candidate_selection_seconds": candidate_selection_seconds,
                "segmentation_seconds": segmentation_seconds,
                "memory_building_seconds": memory_building_seconds,
            },
        }

    def run_streaming(
        self,
        utterances: Sequence[Utterance],
        dialogue_id: str | None = None,
        *,
        chunk_size: int = 40,
    ) -> Dict[str, object]:
        if chunk_size <= 0:
            raise ValueError("chunk_size must be positive")
        if len(utterances) <= chunk_size:
            return self.run(utterances, dialogue_id=dialogue_id)

        print("[pipeline] Starting streaming pipeline run")
        print(f"[pipeline] Input utterances: {len(utterances)}")
        print(f"[pipeline] Streaming chunk size: {chunk_size}")
        if dialogue_id:
            print(f"[pipeline] Dialogue id: {dialogue_id}")

        finalized_segments: List[Segment] = []
        finalized_episodes = []
        all_candidates: Dict[tuple[int, int], Dict[str, Any]] = {}
        all_decisions: List[Dict[str, object]] = []
        carry_segment: Segment | None = None
        next_segment_index = 0
        chunk_reports: List[Dict[str, Any]] = []

        candidate_seconds = 0.0
        segmentation_seconds = 0.0
        memory_seconds = 0.0

        cursor = 0
        chunk_index = 0
        while cursor < len(utterances):
            chunk_utts = list(utterances[cursor : cursor + chunk_size])
            buffer_utts = (list(carry_segment.utterances) if carry_segment else []) + chunk_utts
            print(f"[pipeline] Streaming chunk {chunk_index}: buffer={len(buffer_utts)} new={len(chunk_utts)} carry={len(carry_segment.utterances) if carry_segment else 0}")

            started = time.perf_counter()
            candidates = self.candidate_generator.generate(buffer_utts)
            candidate_seconds += time.perf_counter() - started

            started = time.perf_counter()
            segments, decisions = self._segment(buffer_utts, candidates)
            raw_segment_count = len(segments)
            segments = self._cleanup_merge(segments)
            segmentation_seconds += time.perf_counter() - started
            all_decisions.extend(decisions)

            for candidate in candidates:
                key = (candidate.left_turn_id or -1, candidate.right_turn_id or -1)
                all_candidates[key] = candidate.to_dict()

            carry_segment = None
            finalized_batch: List[Segment] = []
            if segments:
                for seg in segments[:-1]:
                    finalized_batch.append(self._relabel_segment(seg, next_segment_index))
                    next_segment_index += 1
                carry_segment = segments[-1]

            if finalized_batch:
                started = time.perf_counter()
                finalized_episodes.extend(self.memory_builder.build(finalized_batch, dialogue_id=dialogue_id))
                memory_seconds += time.perf_counter() - started
                finalized_segments.extend(finalized_batch)

            chunk_reports.append(
                {
                    "chunk_index": chunk_index,
                    "new_turn_start": chunk_utts[0].turn_id,
                    "new_turn_end": chunk_utts[-1].turn_id,
                    "buffer_turn_start": buffer_utts[0].turn_id,
                    "buffer_turn_end": buffer_utts[-1].turn_id,
                    "candidate_count": len(candidates),
                    "segments_before_cleanup": raw_segment_count,
                    "segments_after_cleanup": len(segments),
                    "finalized_segment_count": len(finalized_batch),
                    "carry_turn_start": carry_segment.utterances[0].turn_id if carry_segment else None,
                    "carry_turn_end": carry_segment.utterances[-1].turn_id if carry_segment else None,
                }
            )

            cursor += len(chunk_utts)
            chunk_index += 1

        if carry_segment is not None:
            final_segment = self._relabel_segment(carry_segment, next_segment_index)
            finalized_segments.append(final_segment)
            started = time.perf_counter()
            finalized_episodes.extend(self.memory_builder.build([final_segment], dialogue_id=dialogue_id))
            memory_seconds += time.perf_counter() - started

        finalized_episodes = self._reindex_episodes(finalized_episodes, dialogue_id=dialogue_id)

        print(f"[pipeline] Streaming pipeline complete with {len(finalized_segments)} segments and {len(finalized_episodes)} episodes")
        return {
            "dialogue_id": dialogue_id,
            "mode": "streaming",
            "chunk_size": chunk_size,
            "chunk_reports": chunk_reports,
            "candidates": list(all_candidates.values()),
            "local_states": [],
            "decisions": [x for x in all_decisions],
            "segments": [s.to_dict() for s in finalized_segments],
            "episodes": [e.to_dict() for e in finalized_episodes],
            "timing": {
                "candidate_selection_seconds": candidate_seconds,
                "segmentation_seconds": segmentation_seconds,
                "memory_building_seconds": memory_seconds,
            },
        }

    @staticmethod
    def extract_memories(result: Dict[str, object], language: str | None = None) -> List[Dict[str, Any]]:
        """Extract compact memory records from a pipeline result."""
        episodes = result.get("episodes", [])
        if not isinstance(episodes, list):
            raise ValueError("result['episodes'] must be a list")

        if language is None:
            return [
                {
                    "dialogue_id": episode.get("dialogue_id"),
                    "episode_id": episode["episode_id"],
                    "utterance_span": episode["utterance_span"],
                    "retrieval_summary_zh": episode["retrieval_summary_zh"],
                    "retrieval_summary_en": episode["retrieval_summary_en"],
                    "key_entities_zh": episode["key_entities_zh"],
                    "key_entities_en": episode["key_entities_en"],
                    "importance": episode["importance"],
                }
                for episode in episodes
            ]

        if language not in {"zh", "en"}:
            raise ValueError("language must be 'zh', 'en', or None")

        return [
            {
                "dialogue_id": episode.get("dialogue_id"),
                "episode_id": episode["episode_id"],
                "utterance_span": episode["utterance_span"],
                "retrieval_summary": episode[f"retrieval_summary_{language}"],
                "key_entities": episode[f"key_entities_{language}"],
                "importance": episode["importance"],
            }
            for episode in episodes
        ]

    def _segment(
        self,
        utterances: Sequence[Utterance],
        candidates: Sequence[CandidateBoundary],
    ) -> Tuple[List[Segment], List[Dict[str, object]]]:
        """Convert candidate boundaries into finalized segments using raw-text validation."""
        candidate_map = {c.boundary_after_turn: c for c in candidates}
        boundaries = sorted(candidate_map.keys())

        current_start = 0
        segments: List[Segment] = []
        decisions_log: List[Dict[str, object]] = []

        for boundary_after_turn in boundaries:
            idx = boundary_after_turn
            if idx - current_start + 1 < self.config.min_segment_len:
                continue

            left_utts = utterances[current_start : idx + 1]
            right_start = idx + 1
            right_end = min(len(utterances), right_start + self.config.right_preview_window)
            right_utts = utterances[right_start:right_end]
            if not right_utts:
                continue

            cand = candidate_map[boundary_after_turn]
            decision = self.transition_judge.judge(
                left_segment=left_utts,
                right_context=right_utts,
                candidate=cand,
            )
            decisions_log.append(
                {
                    "boundary_after_turn": boundary_after_turn,
                    "candidate": cand.to_dict(),
                    "left_segment_turns": [utterance.turn_id for utterance in left_utts],
                    "right_preview_turns": [utterance.turn_id for utterance in right_utts],
                    "decision": decision.to_dict(),
                }
            )

            if decision.should_split:
                seg_id = f"seg_{len(segments):03d}"
                seg_utts = list(utterances[current_start : idx + 1])
                segments.append(
                    Segment(
                        segment_id=seg_id,
                        utterances=seg_utts,
                        local_states=[],
                        segment_state=infer_segment_state(seg_utts),
                    )
                )
                current_start = idx + 1

        if current_start < len(utterances):
            seg_id = f"seg_{len(segments):03d}"
            seg_utts = list(utterances[current_start:])
            segments.append(
                Segment(
                    segment_id=seg_id,
                    utterances=seg_utts,
                    local_states=[],
                    segment_state=infer_segment_state(seg_utts),
                )
            )

        return segments, decisions_log

    def _cleanup_merge(self, segments: Sequence[Segment]) -> List[Segment]:
        """Merge only segments that are too short to stand on their own.

        The current policy is intentionally conservative: adjacent segments are
        kept separate unless the later segment has fewer utterances than
        `min_segment_len`, in which case it is merged into the previous one.
        """
        if not segments:
            return []
        merged: List[Segment] = [segments[0]]
        for seg in segments[1:]:
            prev = merged[-1]
            too_short = len(seg.utterances) < self.config.min_segment_len
            if too_short:
                new_utts = prev.utterances + seg.utterances
                merged[-1] = Segment(
                    segment_id=prev.segment_id,
                    utterances=new_utts,
                    local_states=[],
                    segment_state=infer_segment_state(new_utts),
                )
            else:
                merged.append(seg)
        return merged

    def _relabel_segment(self, segment: Segment, index: int) -> Segment:
        return Segment(
            segment_id=f"seg_{index:03d}",
            utterances=list(segment.utterances),
            local_states=[],
            segment_state=segment.segment_state,
        )

    def _reindex_episodes(self, episodes: Sequence[Any], dialogue_id: str | None = None) -> List[Any]:
        total = len(episodes)
        out = []
        for index, episode in enumerate(episodes):
            episode.dialogue_id = dialogue_id
            episode.episode_index = index
            episode.episode_count = total
            episode.relative_start = round(index / total, 6) if total else 0.0
            episode.relative_end = round((index + 1) / total, 6) if total else 1.0
            suffix = f"ep_{index:03d}"
            episode.episode_id = f"{dialogue_id}:{suffix}" if dialogue_id else suffix
            out.append(episode)
        return out



def load_dialogue(path: str | Path) -> List[Utterance]:
    items = json.loads(Path(path).read_text(encoding="utf-8"))
    return [Utterance(turn_id=int(x["turn_id"]), speaker=x["speaker"], text=x["text"]) for x in items]


def load_sample_dialogue() -> List[Utterance]:
    data_path = files("chronomem.constructor").joinpath("data", "sample_dialogue.json")
    items = json.loads(data_path.read_text(encoding="utf-8"))
    return [Utterance(turn_id=int(x["turn_id"]), speaker=x["speaker"], text=x["text"]) for x in items]
