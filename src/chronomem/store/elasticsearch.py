from __future__ import annotations

from typing import Any, Dict, Iterable, List, Mapping, Sequence

from .store import EpisodeRecord, normalize_episode_records


DEFAULT_ANALYZER = "smartcn"
SUPPORTED_ANALYZERS = {"smartcn", "icu"}


def build_episode_index_config(*, analyzer: str = DEFAULT_ANALYZER) -> Dict[str, Any]:
    if analyzer not in SUPPORTED_ANALYZERS:
        raise ValueError(f"Unsupported analyzer: {analyzer}")

    text_analyzer = "smartcn" if analyzer == "smartcn" else "chronomem_icu"
    settings: Dict[str, Any] = {"analysis": {"analyzer": {}}}
    if analyzer == "icu":
        settings["analysis"]["analyzer"]["chronomem_icu"] = {
            "type": "custom",
            "tokenizer": "icu_tokenizer",
            "filter": ["cjk_width", "lowercase"],
        }

    return {
        "settings": settings,
        "mappings": {
            "dynamic": False,
            "properties": {
                "dialogue_id": {"type": "keyword"},
                "episode_id": {"type": "keyword"},
                "segment_id": {"type": "keyword"},
                "episode_index": {"type": "integer"},
                "episode_count": {"type": "integer"},
                "turn_start": {"type": "integer"},
                "turn_end": {"type": "integer"},
                "utterance_count": {"type": "integer"},
                "relative_start": {"type": "float"},
                "relative_end": {"type": "float"},
                "stable_topic": {
                    "type": "text",
                    "analyzer": text_analyzer,
                    "fields": {"raw": {"type": "keyword"}},
                },
                "discourse_goal": {
                    "type": "text",
                    "analyzer": text_analyzer,
                    "fields": {"raw": {"type": "keyword"}},
                },
                "open_obligations": {"type": "text", "analyzer": text_analyzer},
                "retrieval_summary_zh": {"type": "text", "analyzer": text_analyzer},
                "retrieval_summary_en": {"type": "text", "analyzer": "standard"},
                "raw_text": {
                    "type": "text",
                    "analyzer": text_analyzer,
                    "fields": {"raw": {"type": "keyword", "ignore_above": 4096}},
                },
                "key_entities_zh": {"type": "text", "analyzer": text_analyzer},
                "key_entities_en": {"type": "text", "analyzer": "standard"},
                "importance": {"type": "integer"},
                "token_estimate": {"type": "integer"},
                "source_session_id": {"type": "keyword"},
                "source_timestamp": {"type": "date", "format": "strict_date_optional_time||epoch_millis"},
                "metadata": {"type": "object", "dynamic": True},
            }
        },
    }


class ElasticsearchMemoryStore:
    def __init__(self, client: Any, index_name: str, *, analyzer: str = DEFAULT_ANALYZER) -> None:
        self.client = client
        self.index_name = index_name
        self.analyzer = analyzer

    def index_exists(self) -> bool:
        return bool(self.client.indices.exists(index=self.index_name))

    def create_index(self, *, recreate: bool = False, config: Mapping[str, Any] | None = None) -> Dict[str, Any]:
        if recreate and self.index_exists():
            self.client.indices.delete(index=self.index_name)
        if self.index_exists():
            return {"acknowledged": True, "index": self.index_name, "created": False}
        payload = dict(config or build_episode_index_config(analyzer=self.analyzer))
        return self.client.indices.create(index=self.index_name, **payload)

    def delete_index(self, *, ignore_missing: bool = True) -> None:
        if ignore_missing and not self.index_exists():
            return
        self.client.indices.delete(index=self.index_name)

    def upsert_records(
        self,
        records: Sequence[EpisodeRecord] | Iterable[EpisodeRecord],
        *,
        refresh: bool | str = True,
    ) -> Dict[str, Any]:
        operations: List[Dict[str, Any]] = []
        count = 0
        for record in records:
            operations.append({"index": {"_index": self.index_name, "_id": record.episode_id}})
            operations.append(record.to_dict())
            count += 1
        if not operations:
            return {"errors": False, "items": [], "count": 0}

        try:
            response = self.client.bulk(operations=operations, refresh=refresh)
        except TypeError:
            response = self.client.bulk(body=operations, refresh=refresh)
        payload = dict(response)
        payload["count"] = count
        return payload

    def upsert_pipeline_result(
        self,
        result: Dict[str, Any],
        dialogue_id: str | None = None,
        *,
        source_session_id: str | None = None,
        source_timestamp: str | None = None,
        metadata: Dict[str, Any] | None = None,
        refresh: bool | str = True,
    ) -> Dict[str, Any]:
        records = [
            EpisodeRecord.from_dict(
                {
                    **payload,
                    "source_session_id": source_session_id or payload.get("dialogue_id"),
                    "source_timestamp": source_timestamp,
                    "metadata": dict(metadata or {}),
                }
            )
            for payload in normalize_episode_records(result, dialogue_id=dialogue_id)
        ]
        return self.upsert_records(records, refresh=refresh)

    def delete_dialogue(self, dialogue_id: str, *, refresh: bool | str = True) -> Dict[str, Any]:
        return self.client.delete_by_query(
            index=self.index_name,
            query={"term": {"dialogue_id": dialogue_id}},
            refresh=refresh,
        )
