from __future__ import annotations

import math
import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from typing import Any, Iterable, List, Protocol, Sequence

from chronomem.store import EpisodeRecord, MemoryStore
from chronomem.store.elasticsearch import ElasticsearchMemoryStore

TOKEN_PATTERN = re.compile(r"[A-Za-z0-9_]+")


class Tokenizer(Protocol):
    def tokenize(self, text: str) -> List[str]:
        ...


class TextEncoder(Protocol):
    def encode(self, texts: Sequence[str]) -> List[List[float]]:
        ...


class RegexTokenizer:
    def tokenize(self, text: str) -> List[str]:
        return [token.lower() for token in TOKEN_PATTERN.findall(text)]


class ElasticsearchAnalyzerTokenizer:
    def __init__(
        self,
        client: Any,
        *,
        analyzer: str = "smartcn",
        index_name: str | None = None,
    ) -> None:
        self.client = client
        self.analyzer = analyzer
        self.index_name = index_name

    def tokenize(self, text: str) -> List[str]:
        if not text.strip():
            return []
        payload = {"text": text, "analyzer": self.analyzer}
        response = None
        if self.index_name:
            try:
                response = self.client.indices.analyze(index=self.index_name, **payload)
            except Exception as exc:
                error_type = exc.__class__.__name__
                if error_type != "NotFoundError":
                    raise
        if response is None:
            response = self.client.indices.analyze(**payload)
        return [str(token["token"]).lower() for token in response.get("tokens", []) if token.get("token")]


DEFAULT_TOKENIZER = RegexTokenizer()
DEFAULT_ELASTICSEARCH_ANALYZER = "smartcn"
DEFAULT_HF_DENSE_MODEL = "BAAI/bge-m3"


def _resolve_tokenizer(
    *,
    tokenizer: Tokenizer | None = None,
    es_client: Any | None = None,
    es_analyzer: str = DEFAULT_ELASTICSEARCH_ANALYZER,
    es_index_name: str | None = None,
) -> Tokenizer:
    if tokenizer is not None:
        return tokenizer
    if es_client is not None:
        return ElasticsearchAnalyzerTokenizer(
            es_client,
            analyzer=es_analyzer,
            index_name=es_index_name,
        )
    return DEFAULT_TOKENIZER


class SentenceTransformerEncoder:
    def __init__(
        self,
        model_name: str = DEFAULT_HF_DENSE_MODEL,
        *,
        device: str | None = None,
        cache_folder: str | None = None,
        normalize_embeddings: bool = True,
        trust_remote_code: bool = False,
    ) -> None:
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:  # pragma: no cover
            raise ImportError(
                "sentence-transformers is required for Hugging Face dense retrieval. "
                "Install it with: pip install sentence-transformers"
            ) from exc

        kwargs: dict[str, Any] = {
            "device": device,
            "trust_remote_code": trust_remote_code,
        }
        if cache_folder:
            kwargs["cache_folder"] = cache_folder
        self.model = SentenceTransformer(model_name, **kwargs)
        self.normalize_embeddings = normalize_embeddings

    def encode(self, texts: Sequence[str]) -> List[List[float]]:
        if not texts:
            return []
        normalized_texts = [str(text) for text in texts]
        embeddings = self.model.encode(
            normalized_texts,
            normalize_embeddings=self.normalize_embeddings,
            convert_to_numpy=False,
            show_progress_bar=False,
        )
        normalized_embeddings: List[List[float]] = []
        for vector in embeddings:
            if hasattr(vector, "tolist"):
                values = vector.tolist()
            else:
                values = list(vector)
            normalized_embeddings.append([float(value) for value in values])
        return normalized_embeddings


@dataclass
class RetrievalHit:
    episode_id: str
    dialogue_id: str | None
    score: float
    record: EpisodeRecord
    score_breakdown: dict[str, float] = field(default_factory=dict)


@dataclass
class AggregatedHit:
    dialogue_id: str
    score: float
    supporting_hits: List[RetrievalHit] = field(default_factory=list)


class SparseRetriever:
    def __init__(
        self,
        records: Sequence[EpisodeRecord],
        *,
        k1: float = 1.5,
        b: float = 0.75,
        tokenizer: Tokenizer | None = None,
        es_client: Any | None = None,
        es_analyzer: str = DEFAULT_ELASTICSEARCH_ANALYZER,
        es_index_name: str | None = None,
        es_auto_index: bool = True,
    ) -> None:
        self.records = list(records)
        self.k1 = k1
        self.b = b
        self.es_retriever: ElasticsearchRetriever | None = None
        self.tokenizer = _resolve_tokenizer(
            tokenizer=tokenizer,
            es_client=es_client,
            es_analyzer=es_analyzer,
            es_index_name=es_index_name,
        )
        if es_client is not None and es_index_name:
            from .elasticsearch import ElasticsearchRetriever

            store = ElasticsearchMemoryStore(es_client, es_index_name, analyzer=es_analyzer)
            if es_auto_index:
                store.create_index()
                store.upsert_records(self.records, refresh=True)
            self.es_retriever = ElasticsearchRetriever(es_client, es_index_name)
        self.doc_tokens = [self.tokenizer.tokenize(record.search_text) for record in self.records]
        self.doc_freq: Counter[str] = Counter()
        self.term_freqs: List[Counter[str]] = []
        for tokens in self.doc_tokens:
            counts = Counter(tokens)
            self.term_freqs.append(counts)
            self.doc_freq.update(counts.keys())
        self.doc_lengths = [len(tokens) for tokens in self.doc_tokens]
        self.avg_doc_len = sum(self.doc_lengths) / len(self.doc_lengths) if self.doc_lengths else 0.0

    @classmethod
    def from_store(cls, store: MemoryStore, **kwargs: Any) -> "SparseRetriever":
        return cls(store.records, **kwargs)

    def search(self, query: str, top_k: int = 10) -> List[RetrievalHit]:
        if self.es_retriever is not None:
            hits = self.es_retriever.search(query, top_k=top_k)
            return [
                RetrievalHit(
                    episode_id=hit.episode_id,
                    dialogue_id=hit.dialogue_id,
                    score=hit.score,
                    record=hit.record,
                    score_breakdown={"sparse": hit.score, **hit.score_breakdown},
                )
                for hit in hits
            ]
        query_tokens = self.tokenizer.tokenize(query)
        if not query_tokens:
            return []

        hits: List[RetrievalHit] = []
        for record, tf, doc_len in zip(self.records, self.term_freqs, self.doc_lengths):
            score = 0.0
            for token in query_tokens:
                if token not in tf:
                    continue
                score += self._score_term(token, tf[token], doc_len)
            if score <= 0.0:
                continue
            hits.append(
                RetrievalHit(
                    episode_id=record.episode_id,
                    dialogue_id=record.dialogue_id,
                    score=score,
                    record=record,
                    score_breakdown={"sparse": score},
                )
            )
        hits.sort(key=lambda item: item.score, reverse=True)
        return hits[:top_k]

    def _score_term(self, token: str, term_frequency: int, doc_len: int) -> float:
        num_docs = len(self.records)
        doc_frequency = self.doc_freq.get(token, 0)
        if doc_frequency == 0 or num_docs == 0:
            return 0.0
        idf = math.log(1 + ((num_docs - doc_frequency + 0.5) / (doc_frequency + 0.5)))
        denominator = term_frequency + self.k1 * (1 - self.b + self.b * (doc_len / max(self.avg_doc_len, 1.0)))
        return idf * ((term_frequency * (self.k1 + 1)) / max(denominator, 1e-9))


class DenseRetriever:
    def __init__(
        self,
        records: Sequence[EpisodeRecord],
        *,
        encoder: TextEncoder,
    ) -> None:
        self.records = list(records)
        self.encoder = encoder
        self.doc_embeddings = self.encoder.encode([record.search_text for record in self.records])

    @classmethod
    def from_store(cls, store: MemoryStore, **kwargs: Any) -> "DenseRetriever":
        return cls(store.records, **kwargs)

    @classmethod
    def from_huggingface(
        cls,
        store: MemoryStore,
        *,
        model_name: str = DEFAULT_HF_DENSE_MODEL,
        device: str | None = None,
        cache_folder: str | None = None,
        normalize_embeddings: bool = True,
        trust_remote_code: bool = False,
    ) -> "DenseRetriever":
        encoder = SentenceTransformerEncoder(
            model_name=model_name,
            device=device,
            cache_folder=cache_folder,
            normalize_embeddings=normalize_embeddings,
            trust_remote_code=trust_remote_code,
        )
        return cls.from_store(store, encoder=encoder)

    def search(self, query: str, top_k: int = 10) -> List[RetrievalHit]:
        if not query.strip():
            return []
        query_embedding = self.encoder.encode([query])[0]

        hits: List[RetrievalHit] = []
        for record, embedding in zip(self.records, self.doc_embeddings):
            score = _cosine_similarity(query_embedding, embedding)
            if score <= 0.0:
                continue
            hits.append(
                RetrievalHit(
                    episode_id=record.episode_id,
                    dialogue_id=record.dialogue_id,
                    score=score,
                    record=record,
                    score_breakdown={"dense": score},
                )
            )
        hits.sort(key=lambda item: item.score, reverse=True)
        return hits[:top_k]


class HybridRetriever:
    def __init__(
        self,
        records: Sequence[EpisodeRecord],
        *,
        sparse_weight: float = 0.8,
        dense_weight: float = 0.6,
        metadata_weight: float = 0.2,
        importance_weight: float = 0.05,
        tokenizer: Tokenizer | None = None,
        es_client: Any | None = None,
        es_analyzer: str = DEFAULT_ELASTICSEARCH_ANALYZER,
        es_index_name: str | None = None,
        dense_retriever: DenseRetriever | None = None,
        rrf_k: int = 20,
    ) -> None:
        self.records = list(records)
        self.tokenizer = _resolve_tokenizer(
            tokenizer=tokenizer,
            es_client=es_client,
            es_analyzer=es_analyzer,
            es_index_name=es_index_name,
        )
        self.sparse = SparseRetriever(
            records,
            tokenizer=self.tokenizer,
            es_client=es_client,
            es_analyzer=es_analyzer,
            es_index_name=es_index_name,
        )
        self.sparse_weight = sparse_weight
        self.dense = dense_retriever
        self.dense_weight = dense_weight
        self.metadata_weight = metadata_weight
        self.importance_weight = importance_weight
        self.rrf_k = rrf_k

    @classmethod
    def from_store(cls, store: MemoryStore, **kwargs: Any) -> "HybridRetriever":
        return cls(store.records, **kwargs)

    def search(self, query: str, top_k: int = 10) -> List[RetrievalHit]:
        sparse_ranked = self.sparse.search(query, top_k=max(top_k * 5, 20))
        sparse_hits = {hit.episode_id: hit for hit in sparse_ranked}
        dense_hits = {}
        dense_ranked: List[RetrievalHit] = []
        if self.dense is not None:
            dense_ranked = self.dense.search(query, top_k=max(top_k * 5, 20))
            dense_hits = {hit.episode_id: hit for hit in dense_ranked}
        sparse_rrf = _rrf_score_map(sparse_ranked, k=self.rrf_k)
        dense_rrf = _rrf_score_map(dense_ranked, k=self.rrf_k)
        query_tokens = set(self.tokenizer.tokenize(query))
        if not query_tokens and not dense_hits:
            return []

        hits: List[RetrievalHit] = []
        for record in self.records:
            sparse_raw = sparse_hits.get(record.episode_id).score if record.episode_id in sparse_hits else 0.0
            dense_raw = dense_hits.get(record.episode_id).score if record.episode_id in dense_hits else 0.0
            sparse_score = sparse_rrf.get(record.episode_id, 0.0)
            dense_score = dense_rrf.get(record.episode_id, 0.0)
            metadata_score = _metadata_overlap_score(query_tokens, record, tokenizer=self.tokenizer)
            importance_score = (max(record.importance, 1) - 1) / 4 if record.importance > 1 else 0.0
            combined = (
                self.sparse_weight * sparse_score
                + self.dense_weight * dense_score
                + self.metadata_weight * metadata_score
                + self.importance_weight * importance_score
            )
            if combined <= 0.0:
                continue
            hits.append(
                RetrievalHit(
                    episode_id=record.episode_id,
                    dialogue_id=record.dialogue_id,
                    score=combined,
                    record=record,
                    score_breakdown={
                        "sparse": sparse_score,
                        "sparse_raw": sparse_raw,
                        "dense": dense_score,
                        "dense_raw": dense_raw,
                        "metadata": metadata_score,
                        "importance": importance_score,
                    },
                )
            )
        hits.sort(key=lambda item: item.score, reverse=True)
        return hits[:top_k]


def aggregate_hits_by_dialogue(
    hits: Iterable[RetrievalHit],
    *,
    method: str = "max",
    top_k: int | None = None,
) -> List[AggregatedHit]:
    grouped: dict[str, List[RetrievalHit]] = defaultdict(list)
    for hit in hits:
        if not hit.dialogue_id:
            continue
        grouped[hit.dialogue_id].append(hit)

    aggregated: List[AggregatedHit] = []
    for dialogue_id, grouped_hits in grouped.items():
        grouped_hits.sort(key=lambda item: item.score, reverse=True)
        if method == "sum":
            score = sum(hit.score for hit in grouped_hits)
        elif method == "mean":
            score = sum(hit.score for hit in grouped_hits) / len(grouped_hits)
        else:
            score = grouped_hits[0].score
        aggregated.append(AggregatedHit(dialogue_id=dialogue_id, score=score, supporting_hits=grouped_hits))

    aggregated.sort(key=lambda item: item.score, reverse=True)
    if top_k is None:
        return aggregated
    return aggregated[:top_k]


def _metadata_overlap_score(query_tokens: set[str], record: EpisodeRecord, tokenizer: Tokenizer = DEFAULT_TOKENIZER) -> float:
    metadata_tokens = set(
        tokenizer.tokenize(
            " ".join(
                [
                    record.stable_topic,
                    record.discourse_goal,
                    " ".join(record.key_entities_en),
                    " ".join(record.open_obligations),
                ]
            )
        )
    )
    if not metadata_tokens:
        return 0.0
    overlap = len(query_tokens & metadata_tokens)
    return overlap / len(metadata_tokens)


def _cosine_similarity(left: Sequence[float], right: Sequence[float]) -> float:
    if not left or not right or len(left) != len(right):
        return 0.0
    dot = sum(l * r for l, r in zip(left, right))
    left_norm = math.sqrt(sum(value * value for value in left))
    right_norm = math.sqrt(sum(value * value for value in right))
    if left_norm == 0.0 or right_norm == 0.0:
        return 0.0
    return dot / (left_norm * right_norm)


def _rrf_score_map(hits: Sequence[RetrievalHit], *, k: int) -> dict[str, float]:
    if k <= 0:
        raise ValueError("rrf_k must be positive")
    return {hit.episode_id: 1.0 / (k + rank) for rank, hit in enumerate(hits, start=1)}
