from __future__ import annotations

import json

from flask import Flask, jsonify, render_template, request

from .dataset_builder import build_artifacts
from .retrieval import EmbeddingBackend, LocalVectorIndex, RemoteVectorIndex, RetrievalService, RerankerBackend
from .settings import Settings
from .stores import HybridGraphStore, LocalGraphStore, Neo4jSyncClient, QdrantSyncClient


def create_app(settings: Settings | None = None) -> Flask:
    settings = settings or Settings()
    if not settings.objects_path.exists() or not settings.edges_path.exists():
        missing_sources = settings.missing_source_files()
        if missing_sources:
            missing_list = "\n".join(f"- {path}" for path in missing_sources)
            raise RuntimeError(
                "Sample data files are missing and full source files are not configured. "
                "Set FA_DATA_DIR to a directory containing objects.jsonl and edges.jsonl, "
                "or set FA_EXCEL_DIR/FA_LATEX_PATH before rebuilding.\n"
                f"Missing source files:\n{missing_list}"
            )
        build_artifacts(settings, write_files=True)

    local_graph_store = LocalGraphStore.from_settings(settings)
    neo4j_client = Neo4jSyncClient(settings) if settings.use_neo4j_runtime else None
    graph_store = HybridGraphStore(local_graph_store, neo4j_client)
    embedder = EmbeddingBackend(settings)
    qdrant_client = QdrantSyncClient(settings) if settings.use_qdrant_runtime else None
    if qdrant_client and qdrant_client.ping():
        vector_index = RemoteVectorIndex(local_graph_store, embedder, qdrant_client, settings)
    else:
        vector_index = LocalVectorIndex(local_graph_store, embedder)
    reranker = RerankerBackend(settings)
    retrieval = RetrievalService(graph_store, vector_index, reranker, settings)
    demo_queries = json.loads(settings.demo_queries_path.read_text(encoding="utf-8"))
    summary = json.loads(settings.summary_path.read_text(encoding="utf-8"))

    app = Flask(
        __name__,
        template_folder=str(settings.project_root / "templates"),
        static_folder=str(settings.project_root / "static"),
    )
    app.config["SETTINGS"] = settings
    app.config["GRAPH_STORE"] = graph_store
    app.config["RETRIEVAL"] = retrieval
    app.config["DEMO_QUERIES"] = demo_queries
    app.config["SUMMARY"] = summary

    @app.get("/")
    def index():
        chapters = [
            {"id": obj.object_id, "title": obj.title}
            for obj in local_graph_store.objects.values()
            if obj.object_type == "Chapter"
        ]
        object_types = ["Chapter", "KnowledgePoint", "Theorem", "Example", "Question"]
        return render_template(
            "index.html",
            chapters=chapters,
            object_types=object_types,
            summary=summary,
            demo_queries=demo_queries,
        )

    @app.get("/api/health")
    def health():
        return jsonify(
            {
                "ok": True,
                "summary": summary,
                "runtime": {
                    "vector_index": vector_index.backend_name,
                    "graph": graph_store.backend_name,
                    "embedding": embedder.strategy,
                    "reranker": reranker.strategy,
                },
            }
        )

    @app.get("/api/demo-queries")
    def demo_query_list():
        return jsonify(demo_queries)

    @app.post("/api/search")
    def search():
        payload = request.get_json(force=True, silent=True) or {}
        query_text = (payload.get("query_text") or "").strip()
        if not query_text:
            return jsonify({"error": "query_text 不能为空"}), 400
        chapter_filter = payload.get("chapter_filter") or None
        object_types = payload.get("object_types") or None
        result = retrieval.search(query_text, chapter_filter=chapter_filter, object_types=object_types)
        return jsonify(result)

    @app.get("/api/object/<object_id>")
    def object_detail(object_id: str):
        obj = graph_store.get_object(object_id)
        if obj is None:
            return jsonify({"error": "object not found"}), 404
        return jsonify(
            {
                "object": obj.to_dict(),
                "related_objects": graph_store.related_objects(object_id),
                "graph_context": graph_store.expand_context([object_id]),
                "evidence_paths": graph_store.evidence_paths([object_id]),
            }
        )

    return app
