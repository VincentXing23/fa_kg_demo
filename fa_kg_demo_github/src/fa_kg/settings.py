from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import os


PROJECT_ROOT = Path(__file__).resolve().parents[2]
WORKSPACE_ROOT = PROJECT_ROOT.parent
DEFAULT_DATA_DIR = PROJECT_ROOT / "data" / "sample"
DEFAULT_SOURCE_DIR = PROJECT_ROOT / "data" / "sources"


def env_path(name: str, default: Path) -> Path:
    return Path(os.getenv(name, str(default))).expanduser()


@dataclass(slots=True)
class Settings:
    project_root: Path = PROJECT_ROOT
    workspace_root: Path = WORKSPACE_ROOT
    excel_dir: Path = env_path("FA_EXCEL_DIR", DEFAULT_SOURCE_DIR / "excel")
    latex_path: Path = env_path("FA_LATEX_PATH", DEFAULT_SOURCE_DIR / "main.tex")
    processed_dir: Path = env_path("FA_DATA_DIR", DEFAULT_DATA_DIR)
    embedding_model: str = os.getenv("FA_EMBEDDING_MODEL", "BAAI/bge-m3")
    reranker_model: str = os.getenv("FA_RERANKER_MODEL", "BAAI/bge-reranker-v2-m3")
    allow_model_download: bool = os.getenv("FA_ALLOW_MODEL_DOWNLOAD", "0") == "1"
    use_qdrant_runtime: bool = os.getenv("FA_USE_QDRANT_RUNTIME", "0") == "1"
    use_neo4j_runtime: bool = os.getenv("FA_USE_NEO4J_RUNTIME", "0") == "1"
    qdrant_url: str = os.getenv("FA_QDRANT_URL", "http://127.0.0.1:6333")
    qdrant_collection: str = os.getenv("FA_QDRANT_COLLECTION", "fa_objects")
    qdrant_prefetch_limit: int = int(os.getenv("FA_QDRANT_PREFETCH_LIMIT", "50"))
    neo4j_url: str = os.getenv("FA_NEO4J_URL", "http://127.0.0.1:7474")
    neo4j_user: str = os.getenv("FA_NEO4J_USER", "neo4j")
    neo4j_password: str = os.getenv("FA_NEO4J_PASSWORD", "change-me-local")
    neo4j_database: str = os.getenv("FA_NEO4J_DATABASE", "neo4j")
    rerank_top_k: int = int(os.getenv("FA_RERANK_TOP_K", "10"))
    final_top_k: int = int(os.getenv("FA_FINAL_TOP_K", "5"))
    web_host: str = os.getenv("FA_WEB_HOST", "127.0.0.1")
    web_port: int = int(os.getenv("FA_WEB_PORT", "5050"))

    def missing_source_files(self) -> list[Path]:
        excel_files = [
            "知识点清单（已批注重难点）.xlsx",
            "04-问题图谱（已审核暂无修改）.xlsx",
            "05-知识关系（已审核暂无修改）.xlsx",
        ]
        candidates = [self.latex_path]
        candidates.extend(self.excel_dir / filename for filename in excel_files)
        return [path for path in candidates if not path.exists()]

    def can_build_from_sources(self) -> bool:
        return not self.missing_source_files()

    @property
    def objects_path(self) -> Path:
        return self.processed_dir / "objects.jsonl"

    @property
    def edges_path(self) -> Path:
        return self.processed_dir / "edges.jsonl"

    @property
    def review_path(self) -> Path:
        return self.processed_dir / "manual_review.csv"

    @property
    def demo_queries_path(self) -> Path:
        return self.processed_dir / "demo_queries.json"

    @property
    def summary_path(self) -> Path:
        return self.processed_dir / "summary.json"
