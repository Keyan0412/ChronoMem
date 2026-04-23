from __future__ import annotations

from typing import Any, Dict, List, Mapping

from chronomem.store import EpisodeRecord

from .retriever import RetrievalHit


DEFAULT_TEXT_FIELDS = {
    "retrieval_summary_zh": 4.0,
    "stable_topic": 3.0,
    "key_entities_zh": 3.0,
    "discourse_goal": 2.0,
    "raw_text": 1.5,
    "retrieval_summary_en": 1.5,
    "key_entities_en": 1.0,
    "open_obligations": 1.0,
}

DEFAULT_PHRASE_FIELDS = {
    "stable_topic": 4.0,
    "retrieval_summary_zh": 3.0,
    "raw_text": 2.0,
}

DEFAULT_QUERY_SYNONYMS = {
    "租房": ["选房", "房源", "公寓"],
    "选房": ["租房", "房源", "公寓"],
    "拿不准": ["纠结", "取舍", "怎么选"],
    "结构恢复": ["重建", "表格重建", "列对齐"],
    "表格抽取": ["文档抽取", "结构恢复", "列对齐"],
    "高含水面团": ["佛卡夏", "发黏", "发酵不足"],
    "时间线": ["年代", "人物年代", "事件顺序"],
}


class ElasticsearchRetriever:
    def __init__(
        self,
        client: Any,
        index_name: str,
        *,
        text_fields: Mapping[str, float] | None = None,
        phrase_fields: Mapping[str, float] | None = None,
        query_synonyms: Mapping[str, list[str]] | None = None,
        minimum_should_match: str = "30%",
    ) -> None:
        self.client = client
        self.index_name = index_name
        self.text_fields = dict(text_fields or DEFAULT_TEXT_FIELDS)
        self.phrase_fields = dict(phrase_fields or DEFAULT_PHRASE_FIELDS)
        self.query_synonyms = {key: list(values) for key, values in (query_synonyms or DEFAULT_QUERY_SYNONYMS).items()}
        self.minimum_should_match = minimum_should_match

    def search(
        self,
        query: str,
        top_k: int = 10,
        *,
        dialogue_id: str | None = None,
        source_session_id: str | None = None,
    ) -> List[RetrievalHit]:
        response = self.client.search(index=self.index_name, **self._build_search_body(query, top_k=top_k, dialogue_id=dialogue_id, source_session_id=source_session_id))
        hits = response.get("hits", {}).get("hits", [])
        results: List[RetrievalHit] = []
        for hit in hits:
            source = hit.get("_source", {})
            record = EpisodeRecord.from_dict(source)
            score = float(hit.get("_score", 0.0))
            results.append(
                RetrievalHit(
                    episode_id=record.episode_id,
                    dialogue_id=record.dialogue_id,
                    score=score,
                    record=record,
                    score_breakdown={"elasticsearch": score},
                )
            )
        return results

    def _build_search_body(
        self,
        query: str,
        *,
        top_k: int,
        dialogue_id: str | None = None,
        source_session_id: str | None = None,
    ) -> Dict[str, Any]:
        expanded_query = _expand_query(query, self.query_synonyms)
        should_clauses: List[Dict[str, Any]] = [
            {
                "multi_match": {
                    "query": query,
                    "type": "best_fields",
                    "fields": [f"{field}^{weight:g}" for field, weight in self.text_fields.items()],
                    "minimum_should_match": self.minimum_should_match,
                }
            }
        ]
        if expanded_query != query:
            should_clauses.append(
                {
                    "multi_match": {
                        "query": expanded_query,
                        "type": "best_fields",
                        "fields": [f"{field}^{max(weight * 0.85, 0.1):g}" for field, weight in self.text_fields.items()],
                        "minimum_should_match": self.minimum_should_match,
                    }
                }
            )
        for field, boost in self.phrase_fields.items():
            should_clauses.append({"match_phrase": {field: {"query": query, "boost": boost}}})
        should_clauses.append({"term": {"stable_topic.raw": {"value": query, "boost": 5.0}}})
        filters: List[Dict[str, Any]] = []
        if dialogue_id:
            filters.append({"term": {"dialogue_id": dialogue_id}})
        if source_session_id:
            filters.append({"term": {"source_session_id": source_session_id}})

        query_body: Dict[str, Any] = {"bool": {"should": should_clauses, "minimum_should_match": 1}}
        if filters:
            query_body["bool"]["filter"] = filters

        return {
            "size": top_k,
            "query": query_body,
        }


def _expand_query(query: str, synonyms: Mapping[str, list[str]]) -> str:
    expansions: List[str] = [query]
    for key, values in synonyms.items():
        if key in query:
            expansions.extend(values)
    deduped: List[str] = []
    seen: set[str] = set()
    for item in expansions:
        if item and item not in seen:
            seen.add(item)
            deduped.append(item)
    return " ".join(deduped)
