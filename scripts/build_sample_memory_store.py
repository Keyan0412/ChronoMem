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

from chronomem import DialogueMemoryConstructor, MemoryStore, load_sample_dialogue

DEFAULT_OUTPUT_DIR = REPO_ROOT / "outputs" / "sample_memory_store"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Process the packaged sample dialogue and save the resulting memory store locally."
    )
    parser.add_argument(
        "--dialogue-id",
        default="sample_dialogue",
        help="Dialogue id assigned to the processed sample dialogue.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help=f"Directory for the saved memory artifacts. Default: {DEFAULT_OUTPUT_DIR}",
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
    return parser.parse_args()


def main() -> None:
    load_dotenv()
    args = parse_args()

    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    store_path = args.store_path or output_dir / "memory_store.json"
    episodes_path = args.episodes_path or output_dir / "episodes.jsonl"
    pipeline_output_path = args.pipeline_output_path or output_dir / "pipeline_result.json"

    dialogue = load_sample_dialogue()
    constructor = DialogueMemoryConstructor.from_env(model=args.model)
    result = constructor.run(dialogue, dialogue_id=args.dialogue_id)
    store = MemoryStore.from_pipeline_result(result, dialogue_id=args.dialogue_id)

    pipeline_output_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    store.save(store_path)
    store.save_jsonl(episodes_path)

    print(f"\n[build] dialogue_id={args.dialogue_id}")
    print(f"[build] utterances={len(dialogue)} episodes={len(store)}")
    print(f"[build] saved pipeline result to: {pipeline_output_path}")
    print(f"[build] saved memory store snapshot to: {store_path}")
    print(f"[build] saved episode JSONL to: {episodes_path}")

    print("\n[build] stored memory units:")
    for record in store:
        print(
            f"  {record.episode_id} | turns={record.turn_start}-{record.turn_end} | "
            f"topic={_truncate(record.stable_topic, 40)}"
        )
        print(f"    summary: {_truncate(record.retrieval_summary_en, 100)}")


def _truncate(text: str, limit: int) -> str:
    if len(text) <= limit:
        return text
    return text[: limit - 3] + "..."


if __name__ == "__main__":
    main()
