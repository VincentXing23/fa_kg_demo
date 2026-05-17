from __future__ import annotations

from pathlib import Path
import sys


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from fa_kg.retrieval import EmbeddingBackend, RerankerBackend  # noqa: E402
from fa_kg.settings import Settings  # noqa: E402


def main() -> None:
    settings = Settings()
    if not settings.allow_model_download:
        raise SystemExit("请设置 FA_ALLOW_MODEL_DOWNLOAD=1 后再运行该脚本。")

    embedder = EmbeddingBackend(settings)
    embedder.fit_transform(["泛函分析知识图谱原型模型下载测试"])
    if embedder.strategy in {"lexical-ngram", "uninitialized"}:
        raise SystemExit(
            f"embedding 模型加载失败（当前配置：{settings.embedding_model}）：{embedder.last_error}"
        )

    reranker = RerankerBackend(settings)
    reranker.rerank(
        "什么是压缩映像原理？",
        [{"content_normalized": "名称：压缩映像原理 | 类型：KnowledgePoint | 核心表述：Banach 不动点定理。", "score": 1.0}],
    )
    if reranker.model is None or reranker.tokenizer is None:
        raise SystemExit(
            f"reranker 模型加载失败（当前配置：{settings.reranker_model}）：{reranker.last_error}"
        )

    print(
        "Embedding and reranker models are ready: "
        f"{settings.embedding_model} + {settings.reranker_model}."
    )


if __name__ == "__main__":
    main()
