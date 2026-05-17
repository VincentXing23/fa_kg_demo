from __future__ import annotations

from pathlib import Path
import sys


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from fa_kg.dataset_builder import build_artifacts, load_jsonl  # noqa: E402
from fa_kg.settings import Settings  # noqa: E402
from fa_kg.stores import Neo4jSyncClient  # noqa: E402
from fa_kg.types import KGEdge, KGObject  # noqa: E402


def main() -> None:
    settings = Settings()
    if not settings.objects_path.exists() or not settings.edges_path.exists():
        build_artifacts(settings, write_files=True)
    objects = [KGObject(**row) for row in load_jsonl(settings.objects_path)]
    edges = [KGEdge(**row) for row in load_jsonl(settings.edges_path)]
    client = Neo4jSyncClient(settings)
    if not client.ping():
        raise SystemExit("Neo4j 服务不可用，请先运行 docker compose up -d")
    client.sync(objects, edges)
    print(f"Synced {len(objects)} objects and {len(edges)} edges to Neo4j.")


if __name__ == "__main__":
    main()

