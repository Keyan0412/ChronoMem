from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC = REPO_ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from dotenv import load_dotenv

from chronomem import DialogueMemoryConstructor, MemoryStore, load_dialogue

DEFAULT_DIALOGUE_PATH = REPO_ROOT / "data" / "longmemeval" / "longmemeval_s_entry_000_203turns.json"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run ChronoMem constructor on a cleaned LongMemEval subset and save the resulting memory artifacts."
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=DEFAULT_DIALOGUE_PATH,
        help=f"Path to a cleaned LongMemEval dialogue JSON. Default: {DEFAULT_DIALOGUE_PATH}",
    )
    parser.add_argument(
        "--dialogue-id",
        default=None,
        help="Optional dialogue id override. Defaults to the input filename stem.",
    )
    parser.add_argument(
        "--metadata-path",
        type=Path,
        default=None,
        help="Optional metadata JSON path. Defaults to the input path with .metadata.json suffix when present.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Output directory. Defaults to outputs/<dialogue-id>/",
    )
    parser.add_argument(
        "--store-path",
        type=Path,
        default=None,
        help="Optional explicit memory store snapshot path. Defaults to <output-dir>/memory_store.json",
    )
    parser.add_argument(
        "--episodes-path",
        type=Path,
        default=None,
        help="Optional explicit JSONL export path. Defaults to <output-dir>/episodes.jsonl",
    )
    parser.add_argument(
        "--pipeline-output-path",
        type=Path,
        default=None,
        help="Optional explicit full constructor result path. Defaults to <output-dir>/pipeline_result.json",
    )
    parser.add_argument(
        "--model",
        default=os.getenv("OPENAI_MODEL", "qwen3.5-plus"),
        help="Model name for the OpenAI-compatible API.",
    )
    parser.add_argument(
        "--chunk-size",
        type=int,
        default=40,
        help="Streaming chunk size. Default: 40",
    )
    parser.add_argument(
        "--full-context",
        action="store_true",
        help="Disable streaming and run the constructor on the full dialogue in one pass.",
    )
    return parser.parse_args()


def main() -> None:
    load_dotenv()
    args = parse_args()

    dialogue_id = args.dialogue_id or args.input.stem
    metadata_path = args.metadata_path or _default_metadata_path(args.input)
    metadata = _load_metadata(metadata_path)

    output_dir = args.output_dir or (REPO_ROOT / "outputs" / dialogue_id)
    output_dir.mkdir(parents=True, exist_ok=True)

    store_path = args.store_path or output_dir / "memory_store.json"
    episodes_path = args.episodes_path or output_dir / "episodes.jsonl"
    pipeline_output_path = args.pipeline_output_path or output_dir / "pipeline_result.json"

    dialogue = load_dialogue(args.input)
    constructor = DialogueMemoryConstructor.from_env(model=args.model)
    if args.full_context:
        result = constructor.run(dialogue, dialogue_id=dialogue_id)
    else:
        result = constructor.run_streaming(dialogue, dialogue_id=dialogue_id, chunk_size=args.chunk_size)

    store_metadata = {
        "source_dataset": metadata.get("source_dataset"),
        "source_dialogue_path": str(args.input),
        "source_metadata_path": str(metadata_path) if metadata_path else None,
        "question": metadata.get("question"),
        "question_type": metadata.get("question_type"),
        "answer_session_ids": metadata.get("answer_session_ids", []),
        "selected_session_ids": metadata.get("selected_session_ids", []),
        "constructor_mode": "full_context" if args.full_context else "streaming",
        "constructor_chunk_size": None if args.full_context else args.chunk_size,
    }
    store = MemoryStore.from_pipeline_result(
        result,
        dialogue_id=dialogue_id,
        metadata=store_metadata,
    )

    pipeline_output_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    store.save(store_path)
    store.save_jsonl(episodes_path)

    build_report = {
        "dialogue_id": dialogue_id,
        "input_path": str(args.input),
        "metadata_path": str(metadata_path) if metadata_path else None,
        "question": metadata.get("question"),
        "question_type": metadata.get("question_type"),
        "answer_session_ids": metadata.get("answer_session_ids", []),
        "selected_session_ids": metadata.get("selected_session_ids", []),
        "utterance_count": len(dialogue),
        "episode_count": len(store),
        "constructor_mode": "full_context" if args.full_context else "streaming",
        "constructor_chunk_size": None if args.full_context else args.chunk_size,
        "store_path": str(store_path),
        "episodes_path": str(episodes_path),
        "pipeline_output_path": str(pipeline_output_path),
    }
    (output_dir / "build_report.json").write_text(json.dumps(build_report, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"\n[build] dialogue_id={dialogue_id}")
    print(f"[build] input={args.input}")
    print(f"[build] question={metadata.get('question')}")
    print(
        f"[build] mode={'full_context' if args.full_context else 'streaming'}"
        f"{'' if args.full_context else f' chunk_size={args.chunk_size}'}"
    )
    print(f"[build] utterances={len(dialogue)} episodes={len(store)}")
    print(f"[build] saved pipeline result to: {pipeline_output_path}")
    print(f"[build] saved memory store snapshot to: {store_path}")
    print(f"[build] saved episode JSONL to: {episodes_path}")

    print("\n[build] stored memory units:")
    for record in store:
        print(
            f"  {record.episode_id} | turns={record.turn_start}-{record.turn_end} | "
            f"topic={_truncate(record.stable_topic, 48)}"
        )
        print(f"    summary: {_truncate(record.retrieval_summary_en, 120)}")


def _default_metadata_path(dialogue_path: Path) -> Path | None:
    if dialogue_path.name.endswith(".json"):
        candidate = dialogue_path.with_name(dialogue_path.name.replace(".json", ".metadata.json"))
        if candidate.exists():
            return candidate
    return None


def _load_metadata(path: Path | None) -> dict:
    if path is None or not path.exists():
        return {}
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"Metadata file must contain a JSON object: {path}")
    return payload


def _truncate(text: str, limit: int) -> str:
    if len(text) <= limit:
        return text
    return text[: limit - 3] + "..."


if __name__ == "__main__":
    main()
