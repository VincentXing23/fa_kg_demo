from __future__ import annotations

import json
from pathlib import Path
import sys


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from fa_kg.dataset_builder import build_artifacts  # noqa: E402
from fa_kg.settings import Settings  # noqa: E402


def main() -> None:
    settings = Settings()
    missing_sources = settings.missing_source_files()
    if missing_sources:
        missing_list = "\n".join(f"- {path}" for path in missing_sources)
        raise SystemExit(
            "Full dataset rebuild requires private source files. "
            "Set FA_EXCEL_DIR and FA_LATEX_PATH, then rerun this script.\n"
            f"Missing source files:\n{missing_list}"
        )
    artifacts = build_artifacts(settings, write_files=True)
    print(json.dumps(artifacts["summary"], ensure_ascii=False, indent=2))
    print(f"objects: {settings.objects_path}")
    print(f"edges: {settings.edges_path}")
    print(f"review: {settings.review_path}")
    print(f"demo_queries: {settings.demo_queries_path}")


if __name__ == "__main__":
    main()
