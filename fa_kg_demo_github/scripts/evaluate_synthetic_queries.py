from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
import math
from pathlib import Path
import sys
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[1]
WORKSPACE_ROOT = PROJECT_ROOT.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from fa_kg.retrieval import EmbeddingBackend, LocalVectorIndex, RetrievalService, RerankerBackend  # noqa: E402
from fa_kg.settings import Settings  # noqa: E402
from fa_kg.stores import LocalGraphStore  # noqa: E402


MODE_PROFILES = {
    "lexical": {
        "display_name": "轻量级离线基线",
        "actual_pipeline": "lexical",
        "paper_note": "字符级 n-gram TF-IDF 风格检索；无需外部模型，适合作为可复现基线。",
    },
    "dense": {
        "display_name": "语义向量检索实验组",
        "actual_pipeline": "dense",
        "paper_note": "使用本地缓存的 BGE-M3 进行向量召回；若模型不可用，结果会标记为 fallback。",
    },
    "dense-rerank": {
        "display_name": "语义向量检索 + 重排实验组",
        "actual_pipeline": "dense-rerank",
        "paper_note": "使用本地缓存的 BGE-M3 召回，并用 BGE reranker 对候选对象重排。",
    },
    "dense-rerank-graph": {
        "display_name": "图谱上下文增强展示",
        "actual_pipeline": "dense-rerank",
        "paper_note": "兼容性别名：排序管线等同 dense-rerank；图谱上下文用于补充相关对象和证据路径，不代表独立排序方法。",
    },
}


def build_settings(mode: str) -> Settings:
    if mode == "lexical":
        return Settings(
            embedding_model="__missing_embedding_model__",
            reranker_model="__missing_reranker_model__",
            allow_model_download=False,
            use_qdrant_runtime=False,
            use_neo4j_runtime=False,
        )
    if mode == "dense":
        return Settings(
            reranker_model="__missing_reranker_model__",
            allow_model_download=False,
            use_qdrant_runtime=False,
            use_neo4j_runtime=False,
        )
    if mode in ("dense-rerank", "dense-rerank-graph"):
        return Settings(
            allow_model_download=False,
            use_qdrant_runtime=False,
            use_neo4j_runtime=False,
        )
    return Settings(allow_model_download=False, use_qdrant_runtime=False, use_neo4j_runtime=False)


def reciprocal_rank(top_ids: list[str], expected_ids: set[str]) -> float:
    for index, object_id in enumerate(top_ids, start=1):
        if object_id in expected_ids:
            return 1.0 / index
    return 0.0


def precision_at_k(top_ids: list[str], expected_ids: set[str], k: int) -> float:
    if k <= 0:
        return 0.0
    return len(set(top_ids[:k]) & expected_ids) / k


def recall_at_k(top_ids: list[str], expected_ids: set[str], k: int) -> float:
    if not expected_ids:
        return 0.0
    return len(set(top_ids[:k]) & expected_ids) / len(expected_ids)


def average_precision_at_k(top_ids: list[str], expected_ids: set[str], k: int) -> float:
    if not expected_ids:
        return 0.0
    score = 0.0
    hits = 0
    for index, object_id in enumerate(top_ids[:k], start=1):
        if object_id not in expected_ids:
            continue
        hits += 1
        score += hits / index
    return score / min(len(expected_ids), k)


def ndcg_at_k(top_ids: list[str], expected_ids: set[str], k: int) -> float:
    if not expected_ids:
        return 0.0
    dcg = 0.0
    for index, object_id in enumerate(top_ids[:k], start=1):
        if object_id in expected_ids:
            dcg += 1.0 / math.log2(index + 1)
    ideal_hits = min(len(expected_ids), k)
    ideal_dcg = sum(1.0 / math.log2(index + 1) for index in range(1, ideal_hits + 1))
    return dcg / (ideal_dcg or 1.0)


def mean_metric(rows: list[dict[str, Any]], key: str) -> float:
    if not rows:
        return 0.0
    return sum(float(row.get(key, 0.0)) for row in rows) / len(rows)


def aggregate_metrics(rows: list[dict[str, Any]]) -> dict[str, Any]:
    metric_keys = [
        "Hit@1",
        "Hit@3",
        "Hit@5",
        "Precision@1",
        "Precision@3",
        "Precision@5",
        "Recall@1",
        "Recall@3",
        "Recall@5",
        "MRR",
        "MAP@5",
        "nDCG@5",
        "ContextHit@5",
        "GraphContextRecall@1",
        "GraphContextRecall@3",
        "GraphContextRecall@5",
        "GraphOnlyRecovery@5",
        "GraphSupplementHit@5",
        "ChapterFilterCompliance@1",
        "ChapterFilterCompliance@3",
        "ChapterFilterCompliance@5",
    ]
    result: dict[str, Any] = {"count": len(rows)}
    for key in metric_keys:
        result[key] = mean_metric(rows, key)
    # Backward-compatible aliases used by older table scripts.
    result["ChapterAccuracy@1"] = result["ChapterFilterCompliance@1"]
    result["ChapterAccuracy@3"] = result["ChapterFilterCompliance@3"]
    result["ChapterAccuracy@5"] = result["ChapterFilterCompliance@5"]
    return result


def group_metrics(rows: list[dict[str, Any]], group_key: str) -> dict[str, Any]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[str(row.get(group_key) or "unknown")].append(row)
    return {key: aggregate_metrics(value) for key, value in sorted(grouped.items())}


def summarize_backends(backends: list[dict[str, Any]], settings: Settings) -> dict[str, Any]:
    def counter_for(key: str) -> dict[str, int]:
        return dict(Counter(str(item.get(key) or "unknown") for item in backends))

    embedding = counter_for("embedding")
    reranker = counter_for("reranker")
    vector_index = counter_for("vector_index")
    graph = counter_for("graph")
    errors = {
        "embedding_error": sorted({item.get("embedding_error", "") for item in backends if item.get("embedding_error")}),
        "reranker_error": sorted({item.get("reranker_error", "") for item in backends if item.get("reranker_error")}),
        "vector_error": sorted({item.get("vector_error", "") for item in backends if item.get("vector_error")}),
        "graph_error": sorted({item.get("graph_error", "") for item in backends if item.get("graph_error")}),
    }
    expects_embedding = settings.embedding_model != "__missing_embedding_model__"
    expects_reranker = settings.reranker_model != "__missing_reranker_model__"
    dense_fallback = expects_embedding and "lexical-ngram" in embedding
    reranker_fallback = expects_reranker and "identity" in reranker
    return {
        "embedding": embedding,
        "reranker": reranker,
        "vector_index": vector_index,
        "graph": graph,
        "errors": errors,
        "dense_fallback_detected": dense_fallback,
        "reranker_fallback_detected": reranker_fallback,
        "paper_result_status": "fallback_or_incomplete" if dense_fallback or reranker_fallback else "usable",
    }


def evaluate(query_file: Path, mode: str) -> dict[str, Any]:
    settings = build_settings(mode)
    graph_store = LocalGraphStore.from_settings(settings)
    retrieval = RetrievalService(
        graph_store,
        LocalVectorIndex(graph_store, EmbeddingBackend(settings)),
        RerankerBackend(settings),
        settings,
    )
    queries = json.loads(query_file.read_text(encoding="utf-8"))
    query_metrics: list[dict[str, Any]] = []
    backend_records: list[dict[str, Any]] = []
    misses = []
    graph_only_recoveries = []

    for item in queries:
        expected_ids = set(item["expected_object_ids"])
        expected_chapter = item.get("chapter_filter")
        result = retrieval.search(item["query_text"], chapter_filter=expected_chapter)
        backend_records.append(result.get("backend", {}))
        
        top_objects = result["top_objects"]
        top_ids = [obj["object_id"] for obj in top_objects]
        graph_node_ids = {node["id"] for node in result["graph_context"]["nodes"]}
        top5_hit = any(object_id in expected_ids for object_id in top_ids[:5])
        graph_hit = bool(expected_ids & graph_node_ids)
        graph_supplement_hit = bool(expected_ids & (graph_node_ids - set(top_ids[:5])))
        
        rr = reciprocal_rank(top_ids, expected_ids)
        row: dict[str, Any] = {
            "id": item["id"],
            "query_text": item["query_text"],
            "query_type": item.get("query_type", "unknown"),
            "chapter_filter": expected_chapter or "none",
            "expected_count": len(expected_ids),
            "answer_cardinality": "multi" if len(expected_ids) > 1 else "single",
            "MRR": rr,
            "MAP@5": average_precision_at_k(top_ids, expected_ids, 5),
            "nDCG@5": ndcg_at_k(top_ids, expected_ids, 5),
            "ContextHit@5": 1.0 if top5_hit or graph_hit else 0.0,
            "GraphOnlyRecovery@5": 1.0 if (not top5_hit and graph_hit) else 0.0,
            "GraphSupplementHit@5": 1.0 if graph_supplement_hit else 0.0,
        }
        for k in (1, 3, 5):
            top_hit = any(object_id in expected_ids for object_id in top_ids[:k])
            row[f"Hit@{k}"] = 1.0 if top_hit else 0.0
            row[f"Precision@{k}"] = precision_at_k(top_ids, expected_ids, k)
            row[f"Recall@{k}"] = recall_at_k(top_ids, expected_ids, k)
            row[f"GraphContextRecall@{k}"] = 1.0 if top_hit or graph_hit else 0.0
            row[f"ChapterFilterCompliance@{k}"] = 0.0

        if expected_chapter:
            for k in (1, 3, 5):
                all_in_chapter = all(
                    graph_store.objects[obj_id].chapter_id == expected_chapter 
                    for obj_id in top_ids[:k]
                )
                row[f"ChapterFilterCompliance@{k}"] = 1.0 if all_in_chapter else 0.0
        query_metrics.append(row)
        
        if rr == 0.0:
            misses.append(
                {
                    "id": item["id"],
                    "query_text": item["query_text"],
                    "expected_object_ids": sorted(expected_ids),
                    "top_object_ids": top_ids,
                    "graph_context_object_ids": sorted(graph_node_ids),
                    "graph_context_recovered": graph_hit,
                }
            )
        if not top5_hit and graph_hit:
            graph_only_recoveries.append(
                {
                    "id": item["id"],
                    "query_text": item["query_text"],
                    "expected_object_ids": sorted(expected_ids),
                    "top_object_ids": top_ids,
                    "graph_context_object_ids": sorted(graph_node_ids),
                }
            )

    overall = aggregate_metrics(query_metrics)
    mode_profile = MODE_PROFILES[mode]
    backend_summary = summarize_backends(backend_records, settings)
    
    result = {
        "mode": mode,
        "display_name": mode_profile["display_name"],
        "actual_pipeline": mode_profile["actual_pipeline"],
        "paper_note": mode_profile["paper_note"],
        "query_count": len(queries),
        "metrics_overall": overall,
        "metrics_by_query_type": group_metrics(query_metrics, "query_type"),
        "metrics_by_chapter": group_metrics(query_metrics, "chapter_filter"),
        "metrics_by_answer_cardinality": group_metrics(query_metrics, "answer_cardinality"),
        "backend_summary": backend_summary,
        "query_metrics": query_metrics,
        "graph_only_recoveries": graph_only_recoveries,
        "misses": misses,
    }
    result.update({key: value for key, value in overall.items() if key != "count"})
    return result


def print_group_table(title: str, groups: dict[str, Any]) -> None:
    print(f"\n=== {title} ===")
    print("group,count,Hit@1,Hit@5,MRR,Recall@5,GraphOnlyRecovery@5")
    for group, metrics in groups.items():
        print(
            f"{group},{metrics['count']},"
            f"{metrics['Hit@1']:.4f},{metrics['Hit@5']:.4f},"
            f"{metrics['MRR']:.4f},{metrics['Recall@5']:.4f},"
            f"{metrics['GraphOnlyRecovery@5']:.4f}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate synthetic retrieval queries.")
    parser.add_argument(
        "--query-file",
        type=Path,
        default=WORKSPACE_ROOT / "论文材料" / "retrieval_eval_queries_synthetic.json",
    )
    parser.add_argument(
        "--mode",
        choices=["lexical", "dense", "dense-rerank", "dense-rerank-graph"],
        default="lexical",
        help="lexical is fast and offline; dense modes use local cache only and report fallback status.",
    )
    parser.add_argument("--json-output", type=Path)
    parser.add_argument("--show-breakdown", action="store_true")
    parser.add_argument("--show-misses", action="store_true")
    args = parser.parse_args()

    result = evaluate(args.query_file, args.mode)
    print(f"mode={result['mode']}")
    print(f"display_name={result['display_name']}")
    print(f"actual_pipeline={result['actual_pipeline']}")
    print(f"queries={result['query_count']}")
    print(f"paper_note={result['paper_note']}")
    print(f"paper_result_status={result['backend_summary']['paper_result_status']}")

    print("\n=== Backend Audit ===")
    print(f"embedding={json.dumps(result['backend_summary']['embedding'], ensure_ascii=False)}")
    print(f"reranker={json.dumps(result['backend_summary']['reranker'], ensure_ascii=False)}")
    print(f"vector_index={json.dumps(result['backend_summary']['vector_index'], ensure_ascii=False)}")
    print(f"graph={json.dumps(result['backend_summary']['graph'], ensure_ascii=False)}")
    print(f"dense_fallback_detected={result['backend_summary']['dense_fallback_detected']}")
    print(f"reranker_fallback_detected={result['backend_summary']['reranker_fallback_detected']}")
    for error_key, values in result["backend_summary"]["errors"].items():
        if values:
            print(f"{error_key}={json.dumps(values, ensure_ascii=False)}")

    print("\n=== Retrieval Metrics ===")
    for key in ("Hit@1", "Hit@3", "Hit@5", "Precision@5", "Recall@5", "MRR", "MAP@5", "nDCG@5"):
        print(f"{key}={result[key]:.4f}")
    
    print("\n=== Graph Context Metrics ===")
    for key in (
        "ContextHit@5",
        "GraphContextRecall@1",
        "GraphContextRecall@3",
        "GraphContextRecall@5",
        "GraphOnlyRecovery@5",
        "GraphSupplementHit@5",
    ):
        print(f"{key}={result[key]:.4f}")
    
    print("\n=== Chapter Filter Compliance (for queries with chapter filter) ===")
    for key in ("ChapterFilterCompliance@1", "ChapterFilterCompliance@3", "ChapterFilterCompliance@5"):
        print(f"{key}={result[key]:.4f}")

    if args.show_breakdown:
        print_group_table("By Query Type", result["metrics_by_query_type"])
        print_group_table("By Chapter", result["metrics_by_chapter"])
        print_group_table("By Answer Cardinality", result["metrics_by_answer_cardinality"])
    
    if args.show_misses:
        print("\n=== Misses (queries where answer not in top-5) ===")
        print(json.dumps(result["misses"], ensure_ascii=False, indent=2))
        print("\n=== Graph-only recoveries (top-5 miss but graph context contains expected object) ===")
        print(json.dumps(result["graph_only_recoveries"], ensure_ascii=False, indent=2))

    if args.json_output:
        args.json_output.parent.mkdir(parents=True, exist_ok=True)
        args.json_output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"\njson_output={args.json_output}")


if __name__ == "__main__":
    main()
