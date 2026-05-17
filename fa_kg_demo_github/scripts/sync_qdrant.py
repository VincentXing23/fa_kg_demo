from __future__ import annotations

from pathlib import Path
import sys


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from fa_kg.dataset_builder import build_artifacts, load_jsonl  # noqa: E402
from fa_kg.retrieval import EmbeddingBackend  # noqa: E402
from fa_kg.settings import Settings  # noqa: E402
from fa_kg.stores import QdrantSyncClient, stable_qdrant_point_id  # noqa: E402
from fa_kg.types import KGObject  # noqa: E402


def main() -> None:
    settings = Settings()
    if not settings.objects_path.exists():
        build_artifacts(settings, write_files=True)
    objects = [KGObject(**row) for row in load_jsonl(settings.objects_path)]
    embedder = EmbeddingBackend(settings)
    texts = [obj.content_normalized for obj in objects]
    matrix = embedder.fit_transform(texts)
    if embedder.strategy == "lexical-ngram":
        raise SystemExit(
            f"未能加载 transformer embedding 模型（当前配置：{settings.embedding_model}）。"
            "请设置 FA_ALLOW_MODEL_DOWNLOAD=1 后重试，或改用本机已缓存的模型。"
        )
    vector_size = int(len(matrix[0]))
    client = QdrantSyncClient(settings)
    if not client.ping():
        raise SystemExit("Qdrant 服务不可用，请先运行 docker compose up -d")
    client.recreate_collection(size=vector_size)
    points = []
    seen_point_ids: set[int] = set()
    for obj, vector in zip(objects, matrix):
        point_id = stable_qdrant_point_id(obj.object_id)
        if point_id in seen_point_ids:
            raise SystemExit(f"检测到 Qdrant 点 ID 冲突：{obj.object_id}")
        seen_point_ids.add(point_id)
        points.append(
            {
                "id": point_id,
                "vector": vector.tolist(),
                "payload": {
                    "qdrant_point_id": point_id,
                    "object_id": obj.object_id,
                    "object_type": obj.object_type,
                    "chapter_id": obj.chapter_id,
                    "chapter_name": obj.chapter_name,
                    "title": obj.title,
                    "keywords": obj.keywords,
                    "aliases": obj.aliases,
                    "difficulty": obj.difficulty,
                    "source_ref": obj.source_ref,
                    "status": obj.status,
                },
            }
        )
    client.upsert(points)
    print(
        f"Synced {len(points)} vectors to Qdrant collection {settings.qdrant_collection} "
        f"with model {settings.embedding_model} ({vector_size} dims)."
    )


if __name__ == "__main__":
    main()
