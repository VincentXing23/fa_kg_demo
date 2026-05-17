from __future__ import annotations

import json
from pathlib import Path
import sys


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from fa_kg.dataset_builder import build_artifacts  # noqa: E402
from fa_kg.retrieval import EmbeddingBackend, LocalVectorIndex, RetrievalService, RerankerBackend  # noqa: E402
from fa_kg.settings import Settings  # noqa: E402
from fa_kg.stores import LocalGraphStore  # noqa: E402


def main() -> None:
    settings = Settings()
    if not settings.objects_path.exists() or not settings.edges_path.exists():
        build_artifacts(settings, write_files=True)
    graph_store = LocalGraphStore.from_settings(settings)
    retrieval = RetrievalService(
        graph_store,
        LocalVectorIndex(graph_store, EmbeddingBackend(settings)),
        RerankerBackend(settings),
        settings,
    )
    queries = json.loads(settings.demo_queries_path.read_text(encoding="utf-8"))
    hits = 0
    for item in queries:
        result = retrieval.search(item["query_text"], chapter_filter=item.get("chapter_filter"))
        top_ids = [obj["object_id"] for obj in result["top_objects"]]
        hit = any(expected in top_ids for expected in item["expected_object_ids"])
        hits += int(hit)
        print(f"[{'OK' if hit else 'NO'}] {item['query_text']} -> {top_ids}")
    hit_rate = hits / len(queries)
    print(f"Hit@5: {hit_rate:.2%}")


if __name__ == "__main__":
    main()
