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

from chronomem import DenseRetriever, HybridRetriever, MemoryStore

DEFAULT_STORE_PATH = REPO_ROOT / "outputs" / "sample_memory_store" / "memory_store.json"
DEFAULT_BENCHMARK_PATH = REPO_ROOT / "docs" / "sample_retrieval_benchmark.json"
DEFAULT_OUTPUT_PATH = REPO_ROOT / "outputs" / "sample_memory_store" / "hybrid_grid_search.json"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run grid search over sparse:dense weight ratios using a local query benchmark."
    )
    parser.add_argument(
        "--store-path",
        type=Path,
        default=DEFAULT_STORE_PATH,
        help=f"Path to a saved MemoryStore snapshot. Default: {DEFAULT_STORE_PATH}",
    )
    parser.add_argument(
        "--benchmark-path",
        type=Path,
        default=DEFAULT_BENCHMARK_PATH,
        help=f"Path to the benchmark JSON with queries and gold episode ids. Default: {DEFAULT_BENCHMARK_PATH}",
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
        "--es-url",
        default=os.getenv("ELASTICSEARCH_URL"),
        help="Optional Elasticsearch URL. When set, sparse tokenization uses Elasticsearch analysis.",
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
    parser.add_argument(
        "--total-main-weight",
        type=float,
        default=1.4,
        help="Total weight budget shared between sparse and dense. Default keeps current 0.8+0.6 = 1.4",
    )
    parser.add_argument(
        "--ratio-step",
        type=float,
        default=0.05,
        help="Step size for sparse ratio search over [0, 1]. Default: 0.05",
    )
    parser.add_argument(
        "--metadata-weight",
        type=float,
        default=0.2,
        help="Fixed metadata weight during search. Default: 0.2",
    )
    parser.add_argument(
        "--importance-weight",
        type=float,
        default=0.05,
        help="Fixed importance weight during search. Default: 0.05",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=3,
        help="Top-k cutoff for recall metrics. Default: 3",
    )
    parser.add_argument(
        "--output-path",
        type=Path,
        default=DEFAULT_OUTPUT_PATH,
        help=f"Where to save the grid search report. Default: {DEFAULT_OUTPUT_PATH}",
    )
    return parser.parse_args()


def main() -> None:
    load_dotenv()
    args = parse_args()

    store = MemoryStore.load(args.store_path)
    benchmark = _load_benchmark(args.benchmark_path)

    sparse_kwargs: dict[str, object] = {}
    if args.es_url:
        try:
            from elasticsearch import Elasticsearch
        except ImportError as exc:
            raise SystemExit(
                "Elasticsearch support requires the 'elasticsearch' Python package. "
                "Install it with: pip install elasticsearch"
            ) from exc
        sparse_kwargs = {
            "es_client": Elasticsearch(args.es_url),
            "es_analyzer": args.es_analyzer,
            "es_index_name": args.es_index_name,
        }

    try:
        dense = DenseRetriever.from_huggingface(
            store,
            model_name=args.dense_model,
            device=args.dense_device,
            cache_folder=args.dense_cache_dir,
        )
    except ImportError as exc:
        raise SystemExit(
            "Dense retrieval requires the 'sentence-transformers' package and its dependencies. "
            "Install them with: pip install sentence-transformers"
        ) from exc

    ratios = _build_ratio_grid(args.ratio_step)
    results = []
    for sparse_ratio in ratios:
        dense_ratio = 1.0 - sparse_ratio
        sparse_weight = args.total_main_weight * sparse_ratio
        dense_weight = args.total_main_weight * dense_ratio
        retriever = HybridRetriever.from_store(
            store,
            sparse_weight=sparse_weight,
            dense_weight=dense_weight,
            metadata_weight=args.metadata_weight,
            importance_weight=args.importance_weight,
            dense_retriever=dense,
            **sparse_kwargs,
        )
        metrics, details = _evaluate_benchmark(retriever, benchmark, top_k=args.top_k)
        results.append(
            {
                "sparse_ratio": sparse_ratio,
                "dense_ratio": dense_ratio,
                "sparse_weight": sparse_weight,
                "dense_weight": dense_weight,
                "metrics": metrics,
                "details": details,
            }
        )

    best = max(
        results,
        key=lambda item: (
            item["metrics"]["hit_at_1"],
            item["metrics"]["mrr"],
            item["metrics"]["recall_at_k"],
        ),
    )

    report = {
        "benchmark_path": str(args.benchmark_path),
        "store_path": str(args.store_path),
        "dense_model": args.dense_model,
        "total_main_weight": args.total_main_weight,
        "metadata_weight": args.metadata_weight,
        "importance_weight": args.importance_weight,
        "top_k": args.top_k,
        "best": best,
        "results": results,
    }

    args.output_path.parent.mkdir(parents=True, exist_ok=True)
    args.output_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"\n[grid-search] benchmark={args.benchmark_path}")
    print(f"[grid-search] store={args.store_path}")
    print(f"[grid-search] dense_model={args.dense_model}")
    print(
        "[grid-search] best ratio "
        f"sparse:dense = {best['sparse_ratio']:.2f}:{best['dense_ratio']:.2f} "
        f"(weights {best['sparse_weight']:.2f}:{best['dense_weight']:.2f})"
    )
    print(
        "[grid-search] best metrics "
        f"hit@1={best['metrics']['hit_at_1']:.3f} "
        f"mrr={best['metrics']['mrr']:.3f} "
        f"recall@{args.top_k}={best['metrics']['recall_at_k']:.3f}"
    )
    print("\n[top results]")
    for item in sorted(
        results,
        key=lambda row: (
            row["metrics"]["hit_at_1"],
            row["metrics"]["mrr"],
            row["metrics"]["recall_at_k"],
        ),
        reverse=True,
    )[:5]:
        print(
            f"  sparse={item['sparse_ratio']:.2f} dense={item['dense_ratio']:.2f} | "
            f"hit@1={item['metrics']['hit_at_1']:.3f} "
            f"mrr={item['metrics']['mrr']:.3f} "
            f"recall@{args.top_k}={item['metrics']['recall_at_k']:.3f}"
        )
    print(f"\n[grid-search] saved report to: {args.output_path}")


def _load_benchmark(path: Path) -> list[dict[str, object]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict) or not isinstance(payload.get("queries"), list):
        raise ValueError("Benchmark file must contain a top-level 'queries' list")
    queries = payload["queries"]
    normalized = []
    for item in queries:
        if not isinstance(item, dict):
            raise ValueError("Each benchmark query entry must be an object")
        query = str(item["query"])
        gold_episode_ids = [str(value) for value in item.get("gold_episode_ids", [])]
        if not gold_episode_ids:
            raise ValueError(f"Benchmark query has no gold episode ids: {query}")
        normalized.append(
            {
                "query": query,
                "gold_episode_ids": gold_episode_ids,
                "note": str(item.get("note", "")),
            }
        )
    return normalized


def _build_ratio_grid(step: float) -> list[float]:
    if step <= 0.0 or step > 1.0:
        raise ValueError("--ratio-step must be in (0, 1]")
    values = []
    current = 0.0
    while current < 1.0 + 1e-9:
        values.append(round(min(current, 1.0), 6))
        current += step
    if values[-1] != 1.0:
        values.append(1.0)
    return values


def _evaluate_benchmark(
    retriever: HybridRetriever,
    benchmark: list[dict[str, object]],
    *,
    top_k: int,
) -> tuple[dict[str, float], list[dict[str, object]]]:
    hit_at_1_total = 0.0
    reciprocal_rank_total = 0.0
    recall_at_k_total = 0.0
    details = []

    for item in benchmark:
        query = str(item["query"])
        gold_episode_ids = set(str(value) for value in item["gold_episode_ids"])
        hits = retriever.search(query, top_k=max(top_k, 10))
        ranked_ids = [hit.episode_id for hit in hits]

        rank = None
        for index, episode_id in enumerate(ranked_ids, start=1):
            if episode_id in gold_episode_ids:
                rank = index
                break

        hit_at_1 = 1.0 if ranked_ids[:1] and ranked_ids[0] in gold_episode_ids else 0.0
        reciprocal_rank = 0.0 if rank is None else 1.0 / rank
        recall_at_k = 1.0 if any(episode_id in gold_episode_ids for episode_id in ranked_ids[:top_k]) else 0.0

        hit_at_1_total += hit_at_1
        reciprocal_rank_total += reciprocal_rank
        recall_at_k_total += recall_at_k

        details.append(
            {
                "query": query,
                "gold_episode_ids": sorted(gold_episode_ids),
                "top_episode_ids": ranked_ids[:top_k],
                "hit_at_1": hit_at_1,
                "reciprocal_rank": reciprocal_rank,
                "recall_at_k": recall_at_k,
            }
        )

    count = max(len(benchmark), 1)
    metrics = {
        "hit_at_1": hit_at_1_total / count,
        "mrr": reciprocal_rank_total / count,
        "recall_at_k": recall_at_k_total / count,
    }
    return metrics, details


if __name__ == "__main__":
    main()
