from __future__ import annotations

from pathlib import Path
import sys


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from fa_kg.app import create_app  # noqa: E402
from fa_kg.settings import Settings  # noqa: E402


def main() -> None:
    settings = Settings()
    app = create_app(settings)
    app.run(host=settings.web_host, port=settings.web_port, debug=False)


if __name__ == "__main__":
    main()

