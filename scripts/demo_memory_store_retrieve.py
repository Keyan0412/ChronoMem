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

from chronomem import (
    DialogueMemoryConstructor,
    HybridRetriever,
    MemoryStore,
    SparseRetriever,
    aggregate_hits_by_dialogue,
    load_dialogue,
    load_sample_dialogue,
)

DEFAULT_OUTPUT_DIR = REPO_ROOT / "outputs" / "memory_store_retrieve_demo"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the full memory construction -> store -> retrieval chain and print readable retrieval results."
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=None,
        help="Optional dialogue JSON path. Defaults to the packaged sample dialogue.",
    )
    parser.add_argument(
        "--dialogue-id",
        default=None,
        help="Dialogue id used for the exported episodes. Defaults to the input filename stem or 'sample_dialogue'.",
    )
    parser.add_argument(
        "--query",
        action="append",
        default=[],
        help="Retrieval query. Repeat this flag to test multiple queries.",
    )
    parser.add_argument(
        "--interactive",
        action="store_true",
        help="After building the store, enter a simple interactive retrieval loop.",
    )
    parser.add_argument(
        "--retriever",
        choices=["sparse", "hybrid"],
        default="hybrid",
        help="Retriever used for episode ranking.",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=5,
        help="Number of episode hits to show per query.",
    )
    parser.add_argument(
        "--aggregate-top-k",
        type=int,
        default=3,
        help="Number of dialogue-level aggregated hits to show per query.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help=f"Directory for saved pipeline and retrieval artifacts. Default: {DEFAULT_OUTPUT_DIR}",
    )
    parser.add_argument(
        "--model",
        default=os.getenv("OPENAI_MODEL", "qwen3.5-plus"),
        help="Model name for the OpenAI-compatible API.",
    )
    parser.add_argument(
        "--es-url",
        default=os.getenv("ELASTICSEARCH_URL"),
        help="Optional Elasticsearch URL. When set, retriever tokenization defaults to Elasticsearch analysis.",
    )
    parser.add_argument(
        "--es-analyzer",
        default=os.getenv("ELASTICSEARCH_ANALYZER", "smartcn"),
        help="Elasticsearch analyzer used when --es-url is provided. Default: smartcn",
    )
    parser.add_argument(
        "--es-index-name",
        default=os.getenv("ELASTICSEARCH_INDEX_NAME", "chronomem-episodes"),
        help="Index name passed to Elasticsearch analyzer calls. Default: chronomem-episodes",
    )
    return parser.parse_args()


def main() -> None:
    load_dotenv()
    args = parse_args()

    dialogue = load_dialogue(args.input) if args.input else load_sample_dialogue()
    dialogue_id = args.dialogue_id or (args.input.stem if args.input else "sample_dialogue")

    constructor = DialogueMemoryConstructor.from_env(model=args.model)
    result = constructor.run(dialogue, dialogue_id=dialogue_id)

    store = MemoryStore.from_pipeline_result(result, dialogue_id=dialogue_id)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    pipeline_output_path = args.output_dir / "pipeline_result.json"
    episodes_output_path = args.output_dir / "episodes.jsonl"
    report_output_path = args.output_dir / "retrieval_report.json"

    pipeline_output_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    store.save_jsonl(episodes_output_path)

    print(f"\n[chain] dialogue_id={dialogue_id}")
    print(f"[chain] utterances={len(dialogue)} episodes={len(store)} retriever={args.retriever}")
    print(f"[chain] saved pipeline result to: {pipeline_output_path}")
    print(f"[chain] saved episode store to: {episodes_output_path}")

    _print_episode_overview(store)

    retriever = _build_retriever(
        args.retriever,
        store,
        es_url=args.es_url,
        es_analyzer=args.es_analyzer,
        es_index_name=args.es_index_name,
    )
    report: dict[str, object] = {
        "dialogue_id": dialogue_id,
        "retriever": args.retriever,
        "episode_count": len(store),
        "queries": [],
    }

    for query in args.query:
        query_report = _run_query(query, retriever, args.top_k, args.aggregate_top_k)
        report["queries"].append(query_report)

    if args.interactive:
        _interactive_loop(retriever, args.top_k, args.aggregate_top_k, report)

    report_output_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n[chain] saved retrieval report to: {report_output_path}")


def _build_retriever(
    name: str,
    store: MemoryStore,
    *,
    es_url: str | None = None,
    es_analyzer: str = "smartcn",
    es_index_name: str | None = None,
) -> SparseRetriever | HybridRetriever:
    kwargs: dict[str, object] = {}
    if es_url:
        try:
            from elasticsearch import Elasticsearch
        except ImportError as exc:
            raise SystemExit(
                "Elasticsearch support requires the 'elasticsearch' Python package. "
                "Install it with: pip install elasticsearch"
            ) from exc

        kwargs.update(
            {
                "es_client": Elasticsearch(es_url),
                "es_analyzer": es_analyzer,
                "es_index_name": es_index_name,
            }
        )
    if name == "sparse":
        return SparseRetriever.from_store(store, **kwargs)
    return HybridRetriever.from_store(store, **kwargs)


def _print_episode_overview(store: MemoryStore) -> None:
    print("\n[episodes] built memory units:")
    for record in store:
        entities = ", ".join(record.key_entities_en[:4]) if record.key_entities_en else "-"
        print(
            f"  {record.episode_id} | turns={record.turn_start}-{record.turn_end} | "
            f"topic={_truncate(record.stable_topic, 32)} | summary={_truncate(record.retrieval_summary_en, 80)}"
        )
        print(f"    entities: {entities}")


def _run_query(
    query: str,
    retriever: SparseRetriever | HybridRetriever,
    top_k: int,
    aggregate_top_k: int,
) -> dict[str, object]:
    print(f"\n[query] {query}")
    episode_hits = retriever.search(query, top_k=top_k)
    dialogue_hits = aggregate_hits_by_dialogue(episode_hits, top_k=aggregate_top_k)

    if not episode_hits:
        print("  no episode hits")
        return {"query": query, "episode_hits": [], "dialogue_hits": []}

    print("  top episode hits:")
    for index, hit in enumerate(episode_hits, start=1):
        breakdown = ", ".join(f"{name}={value:.3f}" for name, value in hit.score_breakdown.items())
        print(
            f"    {index}. {hit.episode_id} | score={hit.score:.3f} | "
            f"turns={hit.record.turn_start}-{hit.record.turn_end} | topic={_truncate(hit.record.stable_topic, 36)}"
        )
        print(f"       summary: {_truncate(hit.record.retrieval_summary_en, 120)}")
        print(f"       entities: {', '.join(hit.record.key_entities_en) if hit.record.key_entities_en else '-'}")
        if breakdown:
            print(f"       breakdown: {breakdown}")

    print("  aggregated dialogue hits:")
    for index, hit in enumerate(dialogue_hits, start=1):
        support_ids = ", ".join(item.episode_id for item in hit.supporting_hits[:3])
        print(f"    {index}. {hit.dialogue_id} | score={hit.score:.3f} | support={support_ids}")

    return {
        "query": query,
        "episode_hits": [
            {
                "episode_id": hit.episode_id,
                "dialogue_id": hit.dialogue_id,
                "score": hit.score,
                "score_breakdown": hit.score_breakdown,
                "turn_start": hit.record.turn_start,
                "turn_end": hit.record.turn_end,
                "stable_topic": hit.record.stable_topic,
                "retrieval_summary_en": hit.record.retrieval_summary_en,
                "key_entities_en": hit.record.key_entities_en,
            }
            for hit in episode_hits
        ],
        "dialogue_hits": [
            {
                "dialogue_id": hit.dialogue_id,
                "score": hit.score,
                "support_episode_ids": [item.episode_id for item in hit.supporting_hits],
            }
            for hit in dialogue_hits
        ],
    }


def _interactive_loop(
    retriever: SparseRetriever | HybridRetriever,
    top_k: int,
    aggregate_top_k: int,
    report: dict[str, object],
) -> None:
    print("\n[interactive] enter a query to search the built memory store. type 'exit' to quit.")
    while True:
        try:
            query = input("> ").strip()
        except EOFError:
            break
        if not query:
            continue
        if query.lower() in {"exit", "quit"}:
            break
        query_report = _run_query(query, retriever, top_k, aggregate_top_k)
        report_queries = report.setdefault("queries", [])
        if isinstance(report_queries, list):
            report_queries.append(query_report)


def _truncate(text: str, limit: int) -> str:
    if len(text) <= limit:
        return text
    return text[: limit - 3] + "..."


if __name__ == "__main__":
    main()
