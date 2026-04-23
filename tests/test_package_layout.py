from __future__ import annotations

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from chronomem import load_sample_dialogue
from chronomem.constructor.config import PipelineConfig
from chronomem.constructor import DialogueMemoryConstructor
from chronomem.constructor.core.schemas import LocalState, ObligationState, Segment, SegmentState, Utterance
from chronomem.constructor.modules.memory_builder import LLMMemoryBuilder
from chronomem.constructor.modules.transition_judge import _coerce_bool
from chronomem.retrieve import (
    DenseRetriever,
    ElasticsearchAnalyzerTokenizer,
    ElasticsearchRetriever,
    HybridRetriever,
    SparseRetriever,
    aggregate_hits_by_dialogue,
)
from chronomem.store import (
    EpisodeRecord,
    ElasticsearchMemoryStore,
    MemoryStore,
    build_episode_index_config,
    export_episode_records,
    load_memory_store_snapshot,
    normalize_episode_records,
)


class FakeLLM:
    def __init__(self, response):
        self.response = response

    def complete_json(self, system_prompt: str, user_prompt: str):
        return self.response


class RecordingLLM:
    instances: list["RecordingLLM"] = []

    def __init__(self, *, api_key: str, model: str, base_url: str | None = None, api_mode: str = "responses", timeout: float | None = None):
        self.api_key = api_key
        self.model = model
        self.base_url = base_url
        self.api_mode = api_mode
        self.timeout = timeout
        RecordingLLM.instances.append(self)

    def complete_json(self, system_prompt: str, user_prompt: str):
        return {}


class CandidateLLM:
    def complete_json(self, system_prompt: str, user_prompt: str):
        return [{"boundary_after_turn": 0, "score": 0.95, "reasoning": "clear topic shift"}]


class TransitionLLM:
    def complete_json(self, system_prompt: str, user_prompt: str):
        return {
            "should_split": True,
            "confidence": 0.9,
            "reasoning": "clear topic change",
        }


class MemoryLLM:
    def complete_json(self, system_prompt: str, user_prompt: str):
        if "hotel booking" in user_prompt:
            return {
                "retrieval_summary_zh": "转向预订酒店并确认房型偏好。",
                "retrieval_summary_en": "Shifted to booking a hotel and confirming room preferences.",
                "key_entities_zh": ["酒店预订", "房型偏好"],
                "key_entities_en": ["hotel booking", "room preferences"],
                "importance": 3,
            }
        return {
            "retrieval_summary_zh": "先讨论航班改签与订单信息。",
            "retrieval_summary_en": "Discussed flight rescheduling and booking details first.",
            "key_entities_zh": ["航班改签", "订单信息"],
            "key_entities_en": ["flight rescheduling", "booking details"],
            "importance": 4,
        }


class FakeIndicesClient:
    def __init__(self) -> None:
        self.exists_value = False
        self.created: list[tuple[str, dict]] = []
        self.deleted: list[str] = []
        self.analyze_calls: list[dict] = []
        self.raise_not_found_on_index_analyze = False

    def exists(self, index: str) -> bool:
        return self.exists_value

    def create(self, index: str, **payload):
        self.created.append((index, payload))
        self.exists_value = True
        return {"acknowledged": True, "index": index}

    def delete(self, index: str):
        self.deleted.append(index)
        self.exists_value = False
        return {"acknowledged": True}

    def analyze(self, index: str | None = None, **payload):
        if index is not None and self.raise_not_found_on_index_analyze:
            raise type("NotFoundError", (Exception,), {})()
        self.analyze_calls.append({"index": index, **payload})
        text = str(payload.get("text", ""))
        if "如何选一套好房子" in text:
            return {"tokens": [{"token": "如何"}, {"token": "选房子"}]}
        if "Discussed a flight booking and asked for the booking number." in text:
            return {"tokens": [{"token": "flight"}, {"token": "booking"}, {"token": "booking"}, {"token": "number"}]}
        if "Discussed hotel booking and room preferences." in text:
            return {"tokens": [{"token": "hotel"}, {"token": "booking"}, {"token": "room"}, {"token": "preferences"}]}
        if "I need the flight booking number" in text:
            return {"tokens": [{"token": "flight"}, {"token": "booking"}, {"token": "number"}]}
        return {"tokens": [{"token": part} for part in text.lower().split() if part]}


class FakeElasticsearchClient:
    def __init__(self) -> None:
        self.indices = FakeIndicesClient()
        self.bulk_calls: list[dict] = []
        self.search_calls: list[dict] = []
        self.delete_by_query_calls: list[dict] = []
        self.search_response: dict = {"hits": {"hits": []}}

    def bulk(self, operations=None, body=None, refresh=True):
        payload = {"operations": operations, "body": body, "refresh": refresh}
        self.bulk_calls.append(payload)
        return {"errors": False, "items": []}

    def search(self, index: str, **payload):
        self.search_calls.append({"index": index, **payload})
        return self.search_response

    def delete_by_query(self, index: str, query: dict, refresh=True):
        payload = {"index": index, "query": query, "refresh": refresh}
        self.delete_by_query_calls.append(payload)
        return {"deleted": 1}


class FakeEncoder:
    def encode(self, texts):
        vectors = []
        for text in texts:
            lowered = text.lower()
            vectors.append(
                [
                    1.0 if "flight" in lowered else 0.0,
                    1.0 if "hotel" in lowered else 0.0,
                    1.0 if "booking" in lowered else 0.0,
                    1.0 if "number" in lowered else 0.0,
                ]
            )
        return vectors


class PackageLayoutTests(unittest.TestCase):
    def test_packaged_sample_dialogue_can_be_loaded(self) -> None:
        utterances = load_sample_dialogue()
        self.assertGreater(len(utterances), 1)
        self.assertEqual(utterances[0].turn_id, 0)

    def test_transition_judge_bool_coercion_handles_string_false(self) -> None:
        self.assertFalse(_coerce_bool("false", default=True))
        self.assertTrue(_coerce_bool("true", default=False))

    def test_memory_builder_outputs_bilingual_fields(self) -> None:
        builder = LLMMemoryBuilder(
            FakeLLM(
                {
                    "retrieval_summary_zh": "围绕双语记忆输出更新了摘要与实体结构。",
                    "retrieval_summary_en": "Updated the summary and entity structure for bilingual memory output.",
                    "key_entities_zh": ["双语记忆", "摘要结构"],
                    "key_entities_en": ["bilingual memory", "summary structure"],
                    "importance": 4,
                }
            )
        )

        segment = Segment(
            segment_id="seg_000",
            utterances=[Utterance(turn_id=0, speaker="user", text="please update the memory builder")],
            local_states=[
                LocalState(
                    turn_id=0,
                    speaker="user",
                    summary_topic="memory builder update",
                    intent="request change",
                    salient_entities=["memory builder"],
                    cue_markers=[],
                    obligation=ObligationState(),
                )
            ],
            segment_state=SegmentState(stable_topic="memory builder", discourse_goal="update bilingual output"),
        )

        episodes = builder.build([segment])

        self.assertEqual(len(episodes), 1)
        episode = episodes[0]
        self.assertIsNone(episode.dialogue_id)
        self.assertEqual(episode.segment_id, "seg_000")
        self.assertEqual(episode.episode_index, 0)
        self.assertEqual(episode.episode_count, 1)
        self.assertEqual(episode.turn_start, 0)
        self.assertEqual(episode.turn_end, 0)
        self.assertEqual(episode.utterance_count, 1)
        self.assertEqual(episode.relative_start, 0.0)
        self.assertEqual(episode.relative_end, 1.0)
        self.assertEqual(episode.stable_topic, "memory builder")
        self.assertEqual(episode.discourse_goal, "update bilingual output")
        self.assertEqual(episode.open_obligations, [])
        self.assertEqual(episode.retrieval_summary_zh, "围绕双语记忆输出更新了摘要与实体结构。")
        self.assertEqual(episode.retrieval_summary_en, "Updated the summary and entity structure for bilingual memory output.")
        self.assertEqual(episode.key_entities_zh, ["双语记忆", "摘要结构"])
        self.assertEqual(episode.key_entities_en, ["bilingual memory", "summary structure"])
        self.assertEqual(episode.retrieval_summary, episode.retrieval_summary_en)
        self.assertEqual(episode.key_entities, episode.key_entities_en)
        self.assertGreaterEqual(episode.token_estimate, 1)

    def test_extract_memories_supports_bilingual_and_single_language_views(self) -> None:
        result = {
            "episodes": [
                {
                    "dialogue_id": None,
                    "episode_id": "ep_000",
                    "utterance_span": [0, 2],
                    "retrieval_summary_zh": "讨论双语记忆抽取。",
                    "retrieval_summary_en": "Discussed bilingual memory extraction.",
                    "key_entities_zh": ["双语记忆", "抽取"],
                    "key_entities_en": ["bilingual memory", "extraction"],
                    "importance": 3,
                }
            ]
        }

        self.assertEqual(
            DialogueMemoryConstructor.extract_memories(result),
            [
                {
                    "dialogue_id": None,
                    "episode_id": "ep_000",
                    "utterance_span": [0, 2],
                    "retrieval_summary_zh": "讨论双语记忆抽取。",
                    "retrieval_summary_en": "Discussed bilingual memory extraction.",
                    "key_entities_zh": ["双语记忆", "抽取"],
                    "key_entities_en": ["bilingual memory", "extraction"],
                    "importance": 3,
                }
            ],
        )
        self.assertEqual(
            DialogueMemoryConstructor.extract_memories(result, language="en"),
            [
                {
                    "dialogue_id": None,
                    "episode_id": "ep_000",
                    "utterance_span": [0, 2],
                    "retrieval_summary": "Discussed bilingual memory extraction.",
                    "key_entities": ["bilingual memory", "extraction"],
                    "importance": 3,
                }
            ],
        )
        self.assertEqual(
            DialogueMemoryConstructor.extract_memories(result, language="zh"),
            [
                {
                    "dialogue_id": None,
                    "episode_id": "ep_000",
                    "utterance_span": [0, 2],
                    "retrieval_summary": "讨论双语记忆抽取。",
                    "key_entities": ["双语记忆", "抽取"],
                    "importance": 3,
                }
            ],
        )

    def test_from_env_supports_stage_specific_models(self) -> None:
        RecordingLLM.instances.clear()
        env = {
            "OPENAI_API_KEY": "test-key",
            "OPENAI_BASE_URL": "https://dashscope.aliyuncs.com/compatible-mode/v1",
            "OPENAI_MODEL": "default-model",
            "OPENAI_MODEL_CANDIDATE": "candidate-model",
            "OPENAI_MODEL_TRANSITION": "transition-model",
            "OPENAI_MODEL_MEMORY": "memory-model",
        }
        with patch.dict(os.environ, env, clear=False):
            with patch("chronomem.constructor.builder.OpenAIJSONLLM", RecordingLLM):
                DialogueMemoryConstructor.from_env()

        models = [instance.model for instance in RecordingLLM.instances]
        self.assertEqual(
            models,
            ["default-model", "candidate-model", "transition-model", "memory-model"],
        )

    def test_run_and_export_include_dialogue_metadata(self) -> None:
        constructor = DialogueMemoryConstructor(
            llm=FakeLLM({}),
            config=PipelineConfig(top_p_candidates=1.0, min_candidate_score=0.1, min_segment_len=1),
            candidate_llm=CandidateLLM(),
            transition_llm=TransitionLLM(),
            memory_llm=MemoryLLM(),
        )

        result = constructor.run(
            [
                Utterance(turn_id=0, speaker="user", text="I need to change my flight."),
                Utterance(turn_id=1, speaker="assistant", text="Sure, what is your booking number?"),
            ],
            dialogue_id="dlg_test",
        )

        self.assertEqual(result["dialogue_id"], "dlg_test")
        episodes = result["episodes"]
        self.assertEqual(len(episodes), 2)
        self.assertEqual(episodes[0]["dialogue_id"], "dlg_test")
        self.assertEqual(episodes[0]["episode_id"], "dlg_test:ep_000")
        self.assertEqual(episodes[1]["episode_id"], "dlg_test:ep_001")
        self.assertEqual(episodes[0]["turn_start"], 0)
        self.assertEqual(episodes[1]["turn_end"], 1)
        self.assertEqual(episodes[0]["segment_id"], "seg_000")
        self.assertEqual(episodes[1]["segment_id"], "seg_001")
        self.assertEqual(result["local_states"], [])
        self.assertEqual(episodes[0]["stable_topic"], "I need to change my flight.")
        self.assertEqual(episodes[0]["open_obligations"], [])
        self.assertGreaterEqual(episodes[0]["token_estimate"], 1)

        normalized = normalize_episode_records(result)
        self.assertEqual(normalized[0]["dialogue_id"], "dlg_test")
        self.assertEqual(normalized[0]["episode_id"], "dlg_test:ep_000")
        self.assertEqual(normalized[1]["episode_count"], 2)

        with tempfile.TemporaryDirectory() as temp_dir:
            output_path = Path(temp_dir) / "episodes.jsonl"
            row_count = export_episode_records(result, output_path)
            self.assertEqual(row_count, 2)
            lines = output_path.read_text(encoding="utf-8").splitlines()
            self.assertEqual(len(lines), 2)
            first_record = json.loads(lines[0])
            self.assertEqual(first_record["dialogue_id"], "dlg_test")
            self.assertEqual(first_record["episode_id"], "dlg_test:ep_000")
            self.assertEqual(first_record["turn_start"], 0)
            self.assertEqual(first_record["stable_topic"], "I need to change my flight.")

    def test_run_streaming_carries_final_segment_into_next_chunk(self) -> None:
        constructor = DialogueMemoryConstructor(
            llm=FakeLLM({}),
            config=PipelineConfig(top_p_candidates=1.0, min_candidate_score=0.1, min_segment_len=1),
            candidate_llm=CandidateLLM(),
            transition_llm=TransitionLLM(),
            memory_llm=MemoryLLM(),
        )

        utterances = [
            Utterance(turn_id=0, speaker="user", text="I need to change my flight."),
            Utterance(turn_id=1, speaker="assistant", text="Sure, what is your booking number?"),
            Utterance(turn_id=2, speaker="user", text="Actually I also need a hotel."),
            Utterance(turn_id=3, speaker="assistant", text="What room type do you prefer?"),
        ]

        result = constructor.run_streaming(utterances, dialogue_id="dlg_stream", chunk_size=2)

        self.assertEqual(result["dialogue_id"], "dlg_stream")
        self.assertEqual(result["mode"], "streaming")
        self.assertEqual(result["chunk_size"], 2)
        self.assertEqual(len(result["chunk_reports"]), 2)
        self.assertEqual(len(result["local_states"]), 0)

        segments = result["segments"]
        self.assertEqual([segment["segment_id"] for segment in segments], ["seg_000", "seg_001", "seg_002"])
        self.assertEqual([segment["utterance_span"] for segment in segments], [[0, 0], [1, 1], [2, 3]])

        episodes = result["episodes"]
        self.assertEqual([episode["episode_id"] for episode in episodes], ["dlg_stream:ep_000", "dlg_stream:ep_001", "dlg_stream:ep_002"])
        self.assertEqual([episode["episode_index"] for episode in episodes], [0, 1, 2])
        self.assertEqual([episode["episode_count"] for episode in episodes], [3, 3, 3])
        self.assertEqual([episode["turn_start"] for episode in episodes], [0, 1, 2])
        self.assertEqual([episode["turn_end"] for episode in episodes], [0, 1, 3])

    def test_store_roundtrip_and_retrieval_workflow(self) -> None:
        records = [
            {
                "dialogue_id": "sess_1",
                "episode_id": "sess_1:ep_000",
                "segment_id": "seg_000",
                "episode_index": 0,
                "episode_count": 1,
                "turn_start": 0,
                "turn_end": 3,
                "utterance_count": 4,
                "relative_start": 0.0,
                "relative_end": 1.0,
                "stable_topic": "flight booking",
                "discourse_goal": "confirm an airline reservation",
                "open_obligations": ["provide booking number"],
                "retrieval_summary_zh": "讨论航班预订与订单号。",
                "retrieval_summary_en": "Discussed a flight booking and asked for the booking number.",
                "key_entities_zh": ["航班预订", "订单号"],
                "key_entities_en": ["flight booking", "booking number"],
                "importance": 4,
                "token_estimate": 18,
                "source_session_id": "sess_1",
                "source_timestamp": "2025-01-01",
            },
            {
                "dialogue_id": "sess_2",
                "episode_id": "sess_2:ep_000",
                "segment_id": "seg_000",
                "episode_index": 0,
                "episode_count": 1,
                "turn_start": 0,
                "turn_end": 2,
                "utterance_count": 3,
                "relative_start": 0.0,
                "relative_end": 1.0,
                "stable_topic": "hotel booking",
                "discourse_goal": "find a hotel room",
                "open_obligations": [],
                "retrieval_summary_zh": "讨论酒店预订和房型。",
                "retrieval_summary_en": "Discussed hotel booking and room preferences.",
                "key_entities_zh": ["酒店预订", "房型"],
                "key_entities_en": ["hotel booking", "room preferences"],
                "importance": 3,
                "token_estimate": 12,
                "source_session_id": "sess_2",
                "source_timestamp": "2025-01-02",
            },
        ]

        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "episodes.jsonl"
            path.write_text("".join(json.dumps(item, ensure_ascii=False) + "\n" for item in records), encoding="utf-8")
            store = MemoryStore.from_jsonl(path)

        self.assertEqual(len(store), 2)
        self.assertEqual(store.dialogue_ids(), ["sess_1", "sess_2"])
        self.assertEqual(store.get_dialogue_records("sess_1")[0].source_session_id, "sess_1")

        with tempfile.TemporaryDirectory() as temp_dir:
            snapshot_path = Path(temp_dir) / "memory_store.json"
            store.save(snapshot_path)
            snapshot_payload = load_memory_store_snapshot(snapshot_path)
            restored_store = MemoryStore.load(snapshot_path)

        self.assertEqual(snapshot_payload["format"], "chronomem.memory_store")
        self.assertEqual(snapshot_payload["record_count"], 2)
        self.assertEqual(len(restored_store), 2)
        self.assertEqual(restored_store.to_dicts(), store.to_dicts())
        self.assertIn("Discussed a flight booking", restored_store.records[0].search_text)

        sparse = SparseRetriever.from_store(store)
        sparse_hits = sparse.search("What was my booking number for the flight?", top_k=2)
        self.assertEqual(sparse_hits[0].dialogue_id, "sess_1")
        self.assertEqual(sparse_hits[0].record.session_id, "sess_1")

        hybrid = HybridRetriever.from_store(store)
        hybrid_hits = hybrid.search("I need the flight booking number", top_k=2)
        self.assertEqual(hybrid_hits[0].dialogue_id, "sess_1")
        self.assertGreater(hybrid_hits[0].score_breakdown["metadata"], 0.0)

        aggregated = aggregate_hits_by_dialogue(hybrid_hits, method="max")
        self.assertEqual(aggregated[0].dialogue_id, "sess_1")
        self.assertEqual(aggregated[0].supporting_hits[0].record.episode_id, "sess_1:ep_000")

    def test_sparse_and_hybrid_default_to_elasticsearch_tokenization_when_client_is_provided(self) -> None:
        records = [
            {
                "dialogue_id": "sess_1",
                "episode_id": "sess_1:ep_000",
                "segment_id": "seg_000",
                "episode_index": 0,
                "episode_count": 1,
                "turn_start": 0,
                "turn_end": 3,
                "utterance_count": 4,
                "relative_start": 0.0,
                "relative_end": 1.0,
                "stable_topic": "flight booking",
                "discourse_goal": "confirm an airline reservation",
                "open_obligations": ["provide booking number"],
                "retrieval_summary_zh": "讨论航班预订与订单号。",
                "retrieval_summary_en": "Discussed a flight booking and asked for the booking number.",
                "key_entities_zh": ["航班预订", "订单号"],
                "key_entities_en": ["flight booking", "booking number"],
                "importance": 4,
                "token_estimate": 18,
            },
            {
                "dialogue_id": "sess_2",
                "episode_id": "sess_2:ep_000",
                "segment_id": "seg_000",
                "episode_index": 0,
                "episode_count": 1,
                "turn_start": 0,
                "turn_end": 2,
                "utterance_count": 3,
                "relative_start": 0.0,
                "relative_end": 1.0,
                "stable_topic": "hotel booking",
                "discourse_goal": "find a hotel room",
                "open_obligations": [],
                "retrieval_summary_zh": "讨论酒店预订和房型。",
                "retrieval_summary_en": "Discussed hotel booking and room preferences.",
                "key_entities_zh": ["酒店预订", "房型"],
                "key_entities_en": ["hotel booking", "room preferences"],
                "importance": 3,
                "token_estimate": 12,
            },
        ]
        store = MemoryStore([EpisodeRecord.from_dict(item) for item in records])

        client = FakeElasticsearchClient()
        client.search_response = {
            "hits": {
                "hits": [
                    {"_score": 6.0, "_source": store.records[0].to_dict()},
                    {"_score": 2.0, "_source": store.records[1].to_dict()},
                ]
            }
        }
        sparse = SparseRetriever.from_store(
            store,
            es_client=client,
            es_analyzer="smartcn",
            es_index_name="chronomem-episodes",
        )
        sparse_hits = sparse.search("I need the flight booking number", top_k=2)
        self.assertEqual(sparse_hits[0].dialogue_id, "sess_1")
        self.assertIsInstance(sparse.tokenizer, ElasticsearchAnalyzerTokenizer)
        self.assertEqual(client.indices.created[0][0], "chronomem-episodes")
        self.assertEqual(client.bulk_calls[0]["operations"][0]["index"]["_id"], "sess_1:ep_000")
        self.assertEqual(client.search_calls[0]["index"], "chronomem-episodes")

        hybrid = HybridRetriever.from_store(
            store,
            es_client=client,
            es_analyzer="smartcn",
            es_index_name="chronomem-episodes",
        )
        hybrid_hits = hybrid.search("I need the flight booking number", top_k=2)
        self.assertEqual(hybrid_hits[0].dialogue_id, "sess_1")
        self.assertGreater(hybrid_hits[0].score_breakdown["metadata"], 0.0)
        self.assertIsInstance(hybrid.tokenizer, ElasticsearchAnalyzerTokenizer)

    def test_dense_and_hybrid_with_dense_signal_rank_expected_record(self) -> None:
        records = [
            EpisodeRecord.from_dict(
                {
                    "dialogue_id": "sess_1",
                    "episode_id": "sess_1:ep_000",
                    "turn_start": 0,
                    "turn_end": 3,
                    "stable_topic": "flight booking",
                    "discourse_goal": "confirm an airline reservation",
                    "retrieval_summary_zh": "讨论航班预订与订单号。",
                    "retrieval_summary_en": "Discussed a flight booking and asked for the booking number.",
                    "key_entities_zh": ["航班预订", "订单号"],
                    "key_entities_en": ["flight booking", "booking number"],
                    "importance": 4,
                }
            ),
            EpisodeRecord.from_dict(
                {
                    "dialogue_id": "sess_2",
                    "episode_id": "sess_2:ep_000",
                    "turn_start": 0,
                    "turn_end": 2,
                    "stable_topic": "hotel booking",
                    "discourse_goal": "find a hotel room",
                    "retrieval_summary_zh": "讨论酒店预订和房型。",
                    "retrieval_summary_en": "Discussed hotel booking and room preferences.",
                    "key_entities_zh": ["酒店预订", "房型"],
                    "key_entities_en": ["hotel booking", "room preferences"],
                    "importance": 3,
                }
            ),
        ]
        store = MemoryStore(records)
        encoder = FakeEncoder()

        dense = DenseRetriever.from_store(store, encoder=encoder)
        dense_hits = dense.search("flight booking number", top_k=2)
        self.assertEqual(dense_hits[0].dialogue_id, "sess_1")
        self.assertGreater(dense_hits[0].score, dense_hits[1].score)

        hybrid = HybridRetriever.from_store(store, dense_retriever=dense)
        hybrid_hits = hybrid.search("flight booking number", top_k=2)
        self.assertEqual(hybrid_hits[0].dialogue_id, "sess_1")
        self.assertGreater(hybrid_hits[0].score_breakdown["dense"], 0.0)
        self.assertAlmostEqual(hybrid_hits[0].score_breakdown["sparse"], 1.0 / 21.0)
        self.assertAlmostEqual(hybrid_hits[0].score_breakdown["dense"], 1.0 / 21.0)
        self.assertGreater(hybrid_hits[0].score_breakdown["sparse_raw"], 0.0)
        self.assertGreater(hybrid_hits[0].score_breakdown["dense_raw"], 0.0)

    def test_elasticsearch_tokenizer_falls_back_to_global_analyzer_when_index_is_missing(self) -> None:
        client = FakeElasticsearchClient()
        client.indices.raise_not_found_on_index_analyze = True

        tokenizer = ElasticsearchAnalyzerTokenizer(
            client,
            analyzer="smartcn",
            index_name="chronomem-episodes",
        )
        tokens = tokenizer.tokenize("如何选一套好房子")

        self.assertEqual(tokens, ["如何", "选房子"])
        self.assertEqual(len(client.indices.analyze_calls), 1)
        self.assertIsNone(client.indices.analyze_calls[0]["index"])

    def test_elasticsearch_store_and_retriever_workflow(self) -> None:
        config = build_episode_index_config(analyzer="smartcn")
        self.assertIn("mappings", config)
        self.assertEqual(config["mappings"]["properties"]["dialogue_id"]["type"], "keyword")
        self.assertIn("raw_text", config["mappings"]["properties"])

        client = FakeElasticsearchClient()
        es_store = ElasticsearchMemoryStore(client, "chronomem-episodes", analyzer="smartcn")
        create_response = es_store.create_index()
        self.assertTrue(create_response["acknowledged"])
        self.assertEqual(client.indices.created[0][0], "chronomem-episodes")

        records = [
            MemoryStore(
                [
                    MemoryStore.from_pipeline_result(
                        {
                            "dialogue_id": "sess_1",
                            "episodes": [
                                {
                                    "dialogue_id": "sess_1",
                                    "episode_id": "sess_1:ep_000",
                                    "segment_id": "seg_000",
                                    "episode_index": 0,
                                    "episode_count": 1,
                                    "turn_start": 0,
                                    "turn_end": 2,
                                    "utterance_span": [0, 2],
                                    "utterance_count": 3,
                                    "relative_start": 0.0,
                                    "relative_end": 1.0,
                                    "stable_topic": "搬家选房",
                                    "discourse_goal": "决定厨房和通勤哪个更重要",
                                    "open_obligations": [],
                                    "retrieval_summary_zh": "围绕选房时厨房面积和通勤便利的权衡进行了讨论。",
                                    "retrieval_summary_en": "Discussed the tradeoff between kitchen space and commute convenience when choosing an apartment.",
                                    "utterances": [
                                        {"turn_id": 0, "speaker": "user", "text": "我在厨房空间和通勤之间纠结。"},
                                        {"turn_id": 1, "speaker": "assistant", "text": "如果经常做饭，优先考虑厨房。"},
                                    ],
                                    "key_entities_zh": ["选房", "厨房面积"],
                                    "key_entities_en": ["apartment selection", "kitchen space"],
                                    "importance": 4,
                                }
                            ],
                        }
                    ).records[0]
                ]
            ).records[0]
        ]
        bulk_response = es_store.upsert_records(records)
        self.assertFalse(bulk_response["errors"])
        self.assertEqual(bulk_response["count"], 1)
        self.assertEqual(client.bulk_calls[0]["operations"][0]["index"]["_id"], "sess_1:ep_000")
        self.assertIn("厨房空间和通勤之间纠结", records[0].raw_text)

        client.search_response = {
            "hits": {
                "hits": [
                    {
                        "_score": 4.2,
                        "_source": records[0].to_dict(),
                    }
                ]
            }
        }
        retriever = ElasticsearchRetriever(client, "chronomem-episodes")
        hits = retriever.search("想租房但拿不准该怎么选", top_k=3)
        self.assertEqual(len(hits), 1)
        self.assertEqual(hits[0].episode_id, "sess_1:ep_000")
        self.assertEqual(hits[0].score_breakdown["elasticsearch"], 4.2)
        search_body = client.search_calls[0]
        self.assertEqual(search_body["index"], "chronomem-episodes")
        self.assertEqual(search_body["size"], 3)
        shoulds = search_body["query"]["bool"]["should"]
        self.assertEqual(shoulds[0]["multi_match"]["query"], "想租房但拿不准该怎么选")
        self.assertIn("选房", shoulds[1]["multi_match"]["query"])
        self.assertIn("raw_text", shoulds[0]["multi_match"]["fields"][4])
        self.assertEqual(shoulds[2]["match_phrase"]["stable_topic"]["query"], "想租房但拿不准该怎么选")

        delete_response = es_store.delete_dialogue("sess_1")
        self.assertEqual(delete_response["deleted"], 1)
        self.assertEqual(client.delete_by_query_calls[0]["query"], {"term": {"dialogue_id": "sess_1"}})


if __name__ == "__main__":
    unittest.main()
