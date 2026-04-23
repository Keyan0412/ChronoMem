from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, Iterator, List, Sequence

STORE_SNAPSHOT_VERSION = 1


@dataclass
class EpisodeRecord:
    dialogue_id: str | None
    episode_id: str
    segment_id: str | None
    episode_index: int
    episode_count: int
    turn_start: int
    turn_end: int
    utterance_count: int
    relative_start: float
    relative_end: float
    stable_topic: str
    discourse_goal: str
    open_obligations: List[str] = field(default_factory=list)
    retrieval_summary_zh: str = ""
    retrieval_summary_en: str = ""
    raw_text: str = ""
    key_entities_zh: List[str] = field(default_factory=list)
    key_entities_en: List[str] = field(default_factory=list)
    importance: int = 1
    token_estimate: int = 0
    source_session_id: str | None = None
    source_timestamp: str | None = None
    metadata: Dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, payload: Dict[str, Any]) -> "EpisodeRecord":
        metadata = payload.get("metadata", {})
        if metadata is None:
            metadata = {}
        if not isinstance(metadata, dict):
            raise ValueError("record.metadata must be a dictionary when provided")

        dialogue_id = payload.get("dialogue_id")
        source_session_id = payload.get("source_session_id", dialogue_id)
        return cls(
            dialogue_id=dialogue_id,
            episode_id=str(payload["episode_id"]),
            segment_id=payload.get("segment_id"),
            episode_index=int(payload.get("episode_index", 0)),
            episode_count=int(payload.get("episode_count", 1)),
            turn_start=int(payload["turn_start"]),
            turn_end=int(payload["turn_end"]),
            utterance_count=int(payload.get("utterance_count", 0)),
            relative_start=float(payload.get("relative_start", 0.0)),
            relative_end=float(payload.get("relative_end", 1.0)),
            stable_topic=str(payload.get("stable_topic", "")),
            discourse_goal=str(payload.get("discourse_goal", "")),
            open_obligations=[str(item) for item in payload.get("open_obligations", [])],
            retrieval_summary_zh=str(payload.get("retrieval_summary_zh", "")),
            retrieval_summary_en=str(payload.get("retrieval_summary_en", "")),
            raw_text=str(payload.get("raw_text", "")),
            key_entities_zh=[str(item) for item in payload.get("key_entities_zh", [])],
            key_entities_en=[str(item) for item in payload.get("key_entities_en", [])],
            importance=int(payload.get("importance", 1)),
            token_estimate=int(payload.get("token_estimate", 0)),
            source_session_id=str(source_session_id) if source_session_id is not None else None,
            source_timestamp=str(payload["source_timestamp"]) if payload.get("source_timestamp") is not None else None,
            metadata=metadata,
        )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "dialogue_id": self.dialogue_id,
            "episode_id": self.episode_id,
            "segment_id": self.segment_id,
            "episode_index": self.episode_index,
            "episode_count": self.episode_count,
            "turn_start": self.turn_start,
            "turn_end": self.turn_end,
            "utterance_count": self.utterance_count,
            "relative_start": self.relative_start,
            "relative_end": self.relative_end,
            "stable_topic": self.stable_topic,
            "discourse_goal": self.discourse_goal,
            "open_obligations": list(self.open_obligations),
            "retrieval_summary_zh": self.retrieval_summary_zh,
            "retrieval_summary_en": self.retrieval_summary_en,
            "raw_text": self.raw_text,
            "key_entities_zh": list(self.key_entities_zh),
            "key_entities_en": list(self.key_entities_en),
            "importance": self.importance,
            "token_estimate": self.token_estimate,
            "source_session_id": self.source_session_id,
            "source_timestamp": self.source_timestamp,
            "metadata": dict(self.metadata),
        }

    @property
    def session_id(self) -> str | None:
        return self.source_session_id or self.dialogue_id

    @property
    def search_text(self) -> str:
        parts = [
            self.retrieval_summary_zh,
            self.retrieval_summary_en,
            self.stable_topic,
            self.discourse_goal,
            " ".join(self.key_entities_zh),
            " ".join(self.key_entities_en),
            " ".join(self.open_obligations),
            self.raw_text,
        ]
        return "\n".join(part for part in parts if part).strip()


class MemoryStore:
    def __init__(self, records: Sequence[EpisodeRecord] | None = None) -> None:
        self.records: List[EpisodeRecord] = list(records or [])

    def __iter__(self) -> Iterator[EpisodeRecord]:
        return iter(self.records)

    def __len__(self) -> int:
        return len(self.records)

    def add(self, record: EpisodeRecord) -> None:
        self.records.append(record)

    def extend(self, records: Iterable[EpisodeRecord]) -> None:
        self.records.extend(records)

    @classmethod
    def from_jsonl(cls, path: str | Path) -> "MemoryStore":
        return cls(load_episode_records(path))

    @classmethod
    def load(cls, path: str | Path) -> "MemoryStore":
        return cls.from_snapshot(path)

    @classmethod
    def from_snapshot(cls, path: str | Path) -> "MemoryStore":
        payload = load_memory_store_snapshot(path)
        return cls([EpisodeRecord.from_dict(record) for record in payload["records"]])

    @classmethod
    def from_pipeline_result(
        cls,
        result: Dict[str, Any],
        dialogue_id: str | None = None,
        *,
        source_session_id: str | None = None,
        source_timestamp: str | None = None,
        metadata: Dict[str, Any] | None = None,
    ) -> "MemoryStore":
        normalized = normalize_episode_records(result, dialogue_id=dialogue_id)
        records = [
            EpisodeRecord.from_dict(
                {
                    **record,
                    "source_session_id": source_session_id or record.get("dialogue_id"),
                    "source_timestamp": source_timestamp,
                    "metadata": dict(metadata or {}),
                }
            )
            for record in normalized
        ]
        return cls(records)

    def get_dialogue_records(self, dialogue_id: str) -> List[EpisodeRecord]:
        return [record for record in self.records if record.dialogue_id == dialogue_id]

    def dialogue_ids(self) -> List[str]:
        seen: set[str] = set()
        ids: List[str] = []
        for record in self.records:
            if record.dialogue_id and record.dialogue_id not in seen:
                seen.add(record.dialogue_id)
                ids.append(record.dialogue_id)
        return ids

    def to_dicts(self) -> List[Dict[str, Any]]:
        return [record.to_dict() for record in self.records]

    def save_jsonl(self, path: str | Path) -> int:
        return write_episode_records(path, self.records)

    def to_snapshot(self) -> Dict[str, Any]:
        return {
            "format": "chronomem.memory_store",
            "version": STORE_SNAPSHOT_VERSION,
            "record_count": len(self.records),
            "records": self.to_dicts(),
        }

    def save(self, path: str | Path) -> None:
        self.save_snapshot(path)

    def save_snapshot(self, path: str | Path) -> None:
        write_memory_store_snapshot(path, self)

    @staticmethod
    def normalize_result(result: Dict[str, Any], dialogue_id: str | None = None) -> List[Dict[str, Any]]:
        return normalize_episode_records(result, dialogue_id=dialogue_id)

    @staticmethod
    def export_result(result: Dict[str, Any], path: str | Path, dialogue_id: str | None = None) -> int:
        return export_episode_records(result, path, dialogue_id=dialogue_id)


def load_episode_records(path: str | Path) -> List[EpisodeRecord]:
    records: List[EpisodeRecord] = []
    with Path(path).open("r", encoding="utf-8") as handle:
        for line_number, raw_line in enumerate(handle, start=1):
            line = raw_line.strip()
            if not line:
                continue
            try:
                payload = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSONL at line {line_number} in {path}") from exc
            if not isinstance(payload, dict):
                raise ValueError(f"Line {line_number} in {path} must decode to a JSON object")
            records.append(EpisodeRecord.from_dict(payload))
    return records


def write_episode_records(path: str | Path, records: Iterable[EpisodeRecord]) -> int:
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with output_path.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record.to_dict(), ensure_ascii=False))
            handle.write("\n")
            count += 1
    return count


def load_memory_store_snapshot(path: str | Path) -> Dict[str, Any]:
    snapshot_path = Path(path)
    try:
        payload = json.loads(snapshot_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid memory store snapshot JSON in {path}") from exc

    if not isinstance(payload, dict):
        raise ValueError("Memory store snapshot must decode to a JSON object")
    if payload.get("format") != "chronomem.memory_store":
        raise ValueError("Unsupported memory store snapshot format")
    version = payload.get("version")
    if version != STORE_SNAPSHOT_VERSION:
        raise ValueError(f"Unsupported memory store snapshot version: {version}")
    records = payload.get("records")
    if not isinstance(records, list):
        raise ValueError("Memory store snapshot must contain a records list")
    return payload


def write_memory_store_snapshot(path: str | Path, store: MemoryStore) -> None:
    snapshot_path = Path(path)
    snapshot_path.parent.mkdir(parents=True, exist_ok=True)
    snapshot_path.write_text(
        json.dumps(store.to_snapshot(), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def normalize_episode_records(
    result: Dict[str, Any],
    dialogue_id: str | None = None,
) -> List[Dict[str, Any]]:
    episodes = result.get("episodes", [])
    if not isinstance(episodes, list):
        raise ValueError("result['episodes'] must be a list")

    resolved_dialogue_id = dialogue_id if dialogue_id is not None else result.get("dialogue_id")
    normalized: List[Dict[str, Any]] = []
    for index, episode in enumerate(episodes):
        if not isinstance(episode, dict):
            raise ValueError("Each episode must be a dictionary")

        turn_start = int(episode.get("turn_start", episode["utterance_span"][0]))
        turn_end = int(episode.get("turn_end", episode["utterance_span"][-1]))
        utterances = episode.get("utterances", [])
        raw_text = "\n".join(_utterance_text(item) for item in utterances if _utterance_text(item))
        stable_topic = str(episode.get("stable_topic", ""))
        discourse_goal = str(episode.get("discourse_goal", ""))
        open_obligations = list(episode.get("open_obligations", []))
        record_dialogue_id = episode.get("dialogue_id", resolved_dialogue_id)
        episode_id = str(episode.get("episode_id", f"ep_{index:03d}"))
        if record_dialogue_id and ":" not in episode_id:
            episode_id = f"{record_dialogue_id}:{episode_id}"

        normalized.append(
            {
                "dialogue_id": record_dialogue_id,
                "episode_id": episode_id,
                "segment_id": episode.get("segment_id"),
                "episode_index": int(episode.get("episode_index", index)),
                "episode_count": int(episode.get("episode_count", len(episodes))),
                "turn_start": turn_start,
                "turn_end": turn_end,
                "utterance_count": int(episode.get("utterance_count", len(utterances))),
                "relative_start": float(episode.get("relative_start", 0.0)),
                "relative_end": float(episode.get("relative_end", 1.0)),
                "stable_topic": stable_topic,
                "discourse_goal": discourse_goal,
                "open_obligations": open_obligations,
                "retrieval_summary_zh": str(episode["retrieval_summary_zh"]),
                "retrieval_summary_en": str(episode["retrieval_summary_en"]),
                "raw_text": str(episode.get("raw_text", raw_text)),
                "key_entities_zh": list(episode.get("key_entities_zh", [])),
                "key_entities_en": list(episode.get("key_entities_en", [])),
                "importance": int(episode.get("importance", 1)),
                "token_estimate": int(episode.get("token_estimate", 0)),
            }
        )
    return normalized


def export_episode_records(
    result: Dict[str, Any],
    path: str | Path,
    dialogue_id: str | None = None,
) -> int:
    records = [EpisodeRecord.from_dict(record) for record in normalize_episode_records(result, dialogue_id=dialogue_id)]
    return write_episode_records(path, records)


def _utterance_text(item: Any) -> str:
    if isinstance(item, dict):
        return str(item.get("text", ""))
    text = getattr(item, "text", None)
    if text is None:
        return ""
    return str(text)
