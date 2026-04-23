from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC = REPO_ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from dotenv import load_dotenv

from chronomem import DenseRetriever, HybridRetriever, MemoryStore, SparseRetriever, aggregate_hits_by_dialogue

DEFAULT_STORE_PATH = REPO_ROOT / "outputs" / "sample_memory_store" / "memory_store.json"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Load a saved memory store snapshot and interactively query it."
    )
    parser.add_argument(
        "--store-path",
        type=Path,
        default=DEFAULT_STORE_PATH,
        help=f"Path to a saved MemoryStore snapshot. Default: {DEFAULT_STORE_PATH}",
    )
    parser.add_argument(
        "--dense-model",
        default=os.getenv("CHRONOMEM_DENSE_MODEL", "BAAI/bge-m3"),
        help="Hugging Face model used for dense retrieval. Default: BAAI/bge-m3",
    )
    parser.add_argument(
        "--dense-device",
        default=os.getenv("CHRONOMEM_DENSE_DEVICE"),
        help="Optional device passed to sentence-transformers, e.g. cpu or cuda.",
    )
    parser.add_argument(
        "--dense-cache-dir",
        default=os.getenv("HF_HOME"),
        help="Optional Hugging Face cache directory for dense model downloads.",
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
        help="Number of dialogue-level hits to show per query.",
    )
    parser.add_argument(
        "--es-url",
        default=os.getenv("ELASTICSEARCH_URL"),
        help="Optional Elasticsearch URL. When set, tokenization defaults to Elasticsearch analysis.",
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

    if not args.store_path.exists():
        raise FileNotFoundError(
            f"Memory store snapshot not found: {args.store_path}. "
            "Run scripts/build_sample_memory_store.py first or pass --store-path."
        )

    store = MemoryStore.load(args.store_path)
    retrievers = _build_retrievers(
        store,
        es_url=args.es_url,
        es_analyzer=args.es_analyzer,
        es_index_name=args.es_index_name,
        dense_model=args.dense_model,
        dense_device=args.dense_device,
        dense_cache_dir=args.dense_cache_dir,
    )

    print(f"\n[store] loaded snapshot from: {args.store_path}")
    print(f"[store] episode_count={len(store)} retrievers=sparse,dense,hybrid")
    _print_episode_overview(store)
    _interactive_loop(retrievers, top_k=args.top_k, aggregate_top_k=args.aggregate_top_k)


def _build_retrievers(
    store: MemoryStore,
    *,
    es_url: str | None = None,
    es_analyzer: str = "smartcn",
    es_index_name: str | None = None,
    dense_model: str = "BAAI/bge-m3",
    dense_device: str | None = None,
    dense_cache_dir: str | None = None,
) -> dict[str, SparseRetriever | DenseRetriever | HybridRetriever]:
    sparse_kwargs: dict[str, object] = {}
    if es_url:
        try:
            from elasticsearch import Elasticsearch
        except ImportError as exc:
            raise SystemExit(
                "Elasticsearch support requires the 'elasticsearch' Python package. "
                "Install it with: pip install elasticsearch"
            ) from exc

        sparse_kwargs.update(
            {
                "es_client": Elasticsearch(es_url),
                "es_analyzer": es_analyzer,
                "es_index_name": es_index_name,
            }
        )

    try:
        dense = DenseRetriever.from_huggingface(
            store,
            model_name=dense_model,
            device=dense_device,
            cache_folder=dense_cache_dir,
        )
    except ImportError as exc:
        raise SystemExit(
            "Dense retrieval requires the 'sentence-transformers' package and its dependencies. "
            "Install them with: pip install sentence-transformers"
        ) from exc

    sparse = SparseRetriever.from_store(store, **sparse_kwargs)
    hybrid = HybridRetriever.from_store(store, dense_retriever=dense, **sparse_kwargs)
    return {"sparse": sparse, "dense": dense, "hybrid": hybrid}


def _interactive_loop(
    retrievers: dict[str, SparseRetriever | DenseRetriever | HybridRetriever],
    *,
    top_k: int,
    aggregate_top_k: int,
) -> None:
    print("\n[interactive] enter a query to search the saved memory store. type 'exit' to quit.")
    while True:
        try:
            query = input("> ").strip()
        except EOFError:
            break
        if not query:
            continue
        if query.lower() in {"exit", "quit"}:
            break
        _run_query(query, retrievers, top_k=top_k, aggregate_top_k=aggregate_top_k)


def _run_query(
    query: str,
    retrievers: dict[str, SparseRetriever | DenseRetriever | HybridRetriever],
    *,
    top_k: int,
    aggregate_top_k: int,
) -> None:
    print(f"\n[query] {query}")
    for name, retriever in retrievers.items():
        episode_hits = retriever.search(query, top_k=top_k)
        dialogue_hits = aggregate_hits_by_dialogue(episode_hits, top_k=aggregate_top_k)

        print(f"  [{name}]")
        if not episode_hits:
            print("    no episode hits")
            continue

        print("    top episode hits:")
        for index, hit in enumerate(episode_hits, start=1):
            breakdown = ", ".join(f"{score_name}={value:.3f}" for score_name, value in hit.score_breakdown.items())
            print(
                f"      {index}. {hit.episode_id} | score={hit.score:.3f} | "
                f"turns={hit.record.turn_start}-{hit.record.turn_end} | topic={_truncate(hit.record.stable_topic, 36)}"
            )
            print(f"         summary: {_truncate(hit.record.retrieval_summary_en, 120)}")
            print(f"         entities: {', '.join(hit.record.key_entities_en) if hit.record.key_entities_en else '-'}")
            if breakdown:
                print(f"         breakdown: {breakdown}")

        print("    aggregated dialogue hits:")
        for index, hit in enumerate(dialogue_hits, start=1):
            support_ids = ", ".join(item.episode_id for item in hit.supporting_hits[:3])
            print(f"      {index}. {hit.dialogue_id} | score={hit.score:.3f} | support={support_ids}")


def _print_episode_overview(store: MemoryStore) -> None:
    print("\n[episodes] loaded memory units:")
    for record in store:
        entities = ", ".join(record.key_entities_en[:4]) if record.key_entities_en else "-"
        print(
            f"  {record.episode_id} | turns={record.turn_start}-{record.turn_end} | "
            f"topic={_truncate(record.stable_topic, 32)} | summary={_truncate(record.retrieval_summary_en, 80)}"
        )
        print(f"    entities: {entities}")


def _truncate(text: str, limit: int) -> str:
    if len(text) <= limit:
        return text
    return text[: limit - 3] + "..."


if __name__ == "__main__":
    main()
