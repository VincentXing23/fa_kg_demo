from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import math
from pathlib import Path
from typing import Any

import numpy as np

from .settings import Settings
from .stores import LocalGraphStore, QdrantSyncClient


@dataclass(slots=True)
class SearchHit:
    object_id: str
    score: float


def resolve_local_model_path(model_name: str) -> str | None:
    hub_root = Path.home() / ".cache" / "huggingface" / "hub"
    cache_dir = hub_root / f"models--{model_name.replace('/', '--')}"
    snapshots_dir = cache_dir / "snapshots"
    if not snapshots_dir.exists():
        return None

    candidates: list[Path] = []
    ref_path = cache_dir / "refs" / "main"
    if ref_path.exists():
        revision = ref_path.read_text(encoding="utf-8").strip()
        if revision:
            candidates.append(snapshots_dir / revision)
    candidates.extend(sorted(snapshots_dir.iterdir(), key=lambda path: path.stat().st_mtime, reverse=True))

    seen: set[Path] = set()
    for candidate in candidates:
        if candidate in seen or not candidate.is_dir():
            continue
        seen.add(candidate)
        if not (candidate / "config.json").exists():
            continue
        if not any((candidate / filename).exists() for filename in ("model.safetensors", "pytorch_model.bin")):
            continue
        return str(candidate)
    return None


class EmbeddingBackend:
    def __init__(self, settings: Settings):
        self.settings = settings
        self.strategy = "uninitialized"
        self.last_error = ""
        self.model = None
        self.tokenizer = None
        self.doc_vectors: Any = None
        self.doc_norms: list[float] = []
        self.idf: dict[str, float] = {}

    def fit_transform(self, texts: list[str]):
        # Skip model loading if embedding model is explicitly disabled
        if self.settings.embedding_model != "__missing_embedding_model__":
            self._ensure_model()
        
        if self.model is not None and self.tokenizer is not None:
            self.strategy = self.settings.embedding_model
            self.doc_vectors = self._encode_transformer(texts)
            return self.doc_vectors
        self.strategy = "lexical-ngram"
        self.doc_vectors, self.doc_norms = self._build_lexical_index(texts)
        return self.doc_vectors

    def transform_query(self, text: str):
        if self.model is None and self.tokenizer is None and self.strategy != "lexical-ngram":
            self._ensure_model()
        if self.strategy != "lexical-ngram" and self.model is not None and self.tokenizer is not None:
            self.strategy = self.settings.embedding_model
            return self._encode_transformer([text])
        vector, norm = self._lexical_query_vector(text)
        return vector, norm

    def similarity(self, query_representation, matrix) -> np.ndarray:
        if self.strategy != "lexical-ngram":
            query_vector = np.asarray(query_representation)
            document_vectors = np.asarray(matrix)
            return (document_vectors @ query_vector.T).ravel()
        query_vector, query_norm = query_representation
        scores = []
        for doc_vector, doc_norm in zip(matrix, self.doc_norms):
            numerator = sum(query_vector.get(term, 0.0) * doc_vector.get(term, 0.0) for term in query_vector)
            denominator = (query_norm * doc_norm) or 1.0
            scores.append(numerator / denominator)
        return np.asarray(scores)

    def _ensure_model(self) -> None:
        if self.model is not None or self.strategy == "lexical-ngram":
            return
        if self.settings.embedding_model == "__missing_embedding_model__":
            self.strategy = "lexical-ngram"
            return
        try:
            from transformers import AutoModel, AutoTokenizer

            model_source = resolve_local_model_path(self.settings.embedding_model) or self.settings.embedding_model
            local_only = model_source != self.settings.embedding_model or not self.settings.allow_model_download
            self.tokenizer = AutoTokenizer.from_pretrained(
                model_source,
                local_files_only=local_only,
                trust_remote_code=True,
            )
            self.model = AutoModel.from_pretrained(
                model_source,
                local_files_only=local_only,
                trust_remote_code=True,
            )
            self.model.eval()
        except Exception as exc:
            self.last_error = str(exc)
            self.model = None
            self.tokenizer = None
            self.strategy = "lexical-ngram"

    def _encode_transformer(self, texts: list[str]) -> np.ndarray:
        import torch

        vectors: list[np.ndarray] = []
        with torch.no_grad():
            batch_size = 8
            for start in range(0, len(texts), batch_size):
                batch = texts[start : start + batch_size]
                inputs = self.tokenizer(
                    batch,
                    padding=True,
                    truncation=True,
                    max_length=1024,
                    return_tensors="pt",
                )
                outputs = self.model(**inputs)
                hidden = outputs.last_hidden_state
                mask = inputs["attention_mask"].unsqueeze(-1)
                pooled = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1)
                normalized = torch.nn.functional.normalize(pooled, p=2, dim=1)
                vectors.extend(normalized.cpu().numpy())
        return np.asarray(vectors)

    def _build_lexical_index(self, texts: list[str]) -> tuple[list[dict[str, float]], list[float]]:
        doc_counters = [Counter(self._char_ngrams(text)) for text in texts]
        doc_freq = Counter()
        for counts in doc_counters:
            for token in counts:
                doc_freq[token] += 1
        total_docs = max(len(doc_counters), 1)
        self.idf = {
            token: math.log((1 + total_docs) / (1 + frequency)) + 1.0
            for token, frequency in doc_freq.items()
        }
        vectors = []
        norms = []
        for counts in doc_counters:
            weighted = {token: count * self.idf[token] for token, count in counts.items()}
            norm = math.sqrt(sum(value * value for value in weighted.values())) or 1.0
            vectors.append(weighted)
            norms.append(norm)
        return vectors, norms

    def _lexical_query_vector(self, text: str) -> tuple[dict[str, float], float]:
        counts = Counter(self._char_ngrams(text))
        weighted = {
            token: count * self.idf.get(token, 1.0)
            for token, count in counts.items()
        }
        norm = math.sqrt(sum(value * value for value in weighted.values())) or 1.0
        return weighted, norm

    def _char_ngrams(self, text: str) -> list[str]:
        cleaned = "".join(character.lower() for character in text if not character.isspace())
        ngrams = []
        for size in (2, 3, 4):
            if len(cleaned) < size:
                continue
            for index in range(len(cleaned) - size + 1):
                ngrams.append(cleaned[index : index + size])
        return ngrams or [cleaned]


class RerankerBackend:
    def __init__(self, settings: Settings):
        self.settings = settings
        self.model = None
        self.tokenizer = None
        self.strategy = "uninitialized"
        self.last_error = ""

    def rerank(self, query: str, candidates: list[dict[str, Any]]) -> list[dict[str, Any]]:
        if not candidates:
            return []
        self._ensure_model()
        if self.model is None or self.tokenizer is None:
            return sorted(candidates, key=lambda item: item["score"], reverse=True)

        import torch

        scores = []
        with torch.no_grad():
            for candidate in candidates:
                inputs = self.tokenizer(
                    query,
                    candidate["content_normalized"],
                    truncation=True,
                    max_length=512,
                    return_tensors="pt",
                )
                logits = self.model(**inputs).logits
                score = float(logits.squeeze().cpu().item())
                scores.append(score)
        reranked = []
        for candidate, score in zip(candidates, scores):
            updated = dict(candidate)
            updated["rerank_score"] = score
            reranked.append(updated)
        self.strategy = self.settings.reranker_model
        return sorted(reranked, key=lambda item: item["rerank_score"], reverse=True)

    def _ensure_model(self) -> None:
        if self.model is not None:
            return
        if self.settings.reranker_model == "__missing_reranker_model__":
            self.strategy = "identity"
            return
        try:
            from transformers import AutoModelForSequenceClassification, AutoTokenizer

            model_source = resolve_local_model_path(self.settings.reranker_model) or self.settings.reranker_model
            local_only = model_source != self.settings.reranker_model or not self.settings.allow_model_download
            self.tokenizer = AutoTokenizer.from_pretrained(
                model_source,
                local_files_only=local_only,
                trust_remote_code=True,
            )
            self.model = AutoModelForSequenceClassification.from_pretrained(
                model_source,
                local_files_only=local_only,
                trust_remote_code=True,
            )
            self.model.eval()
        except Exception as exc:
            self.last_error = str(exc)
            self.model = None
            self.tokenizer = None
            self.strategy = "identity"


class VectorIndexBase:
    def __init__(self, graph_store: LocalGraphStore, embedder: EmbeddingBackend):
        self.graph_store = graph_store
        self.embedder = embedder
        self.backend_name = "local-vector"
        self.last_error = ""

    def _adjust_score(self, query_text: str, obj, base_score: float) -> float:
        type_weight = {
            "KnowledgePoint": 1.12,
            "Theorem": 1.04,
            "Example": 0.98,
            "Question": 0.82,
            "Chapter": 0.9,
        }.get(obj.object_type, 1.0)

        query_clean = self._clean_text(query_text)
        title_clean = self._clean_text(obj.title)
        bonus = 0.0
        if title_clean and (title_clean in query_clean or query_clean in title_clean):
            bonus += 0.35

        overlap = self._ngram_overlap(query_clean, title_clean)
        bonus += 0.22 * overlap

        for alias in obj.aliases:
            alias_clean = self._clean_text(alias)
            if alias_clean and alias_clean != title_clean and alias_clean in query_clean:
                bonus += 0.12

        return base_score * type_weight + bonus

    def _clean_text(self, text: str) -> str:
        return "".join(character.lower() for character in text if not character.isspace())

    def _ngram_overlap(self, left: str, right: str) -> float:
        if not left or not right:
            return 0.0
        left_terms = set(self._char_ngrams(left))
        right_terms = set(self._char_ngrams(right))
        if not left_terms or not right_terms:
            return 0.0
        return len(left_terms & right_terms) / max(min(len(left_terms), len(right_terms)), 1)

    def _char_ngrams(self, text: str) -> list[str]:
        return self.embedder._char_ngrams(text)


class LocalVectorIndex(VectorIndexBase):
    def __init__(self, graph_store: LocalGraphStore, embedder: EmbeddingBackend):
        super().__init__(graph_store, embedder)
        self.object_ids = list(graph_store.objects.keys())
        self.texts = [graph_store.objects[object_id].content_normalized for object_id in self.object_ids]
        self.matrix = embedder.fit_transform(self.texts)

    def search(
        self,
        query_text: str,
        *,
        top_k: int = 20,
        chapter_filter: str | None = None,
        object_types: list[str] | None = None,
    ) -> list[SearchHit]:
        query_vector = self.embedder.transform_query(query_text)
        scores = self.embedder.similarity(query_vector, self.matrix)
        indexed = list(zip(self.object_ids, scores))
        indexed.sort(key=lambda item: item[1], reverse=True)

        filtered = []
        for object_id, score in indexed:
            obj = self.graph_store.objects[object_id]
            if chapter_filter and obj.chapter_id != chapter_filter:
                continue
            if object_types and obj.object_type not in object_types:
                continue
            adjusted_score = self._adjust_score(query_text, obj, float(score))
            filtered.append(SearchHit(object_id=object_id, score=adjusted_score))
            if len(filtered) >= top_k:
                break
        filtered.sort(key=lambda item: item.score, reverse=True)
        return filtered

class RemoteVectorIndex(VectorIndexBase):
    def __init__(
        self,
        graph_store: LocalGraphStore,
        embedder: EmbeddingBackend,
        qdrant_client: QdrantSyncClient,
        settings: Settings,
    ):
        super().__init__(graph_store, embedder)
        self.qdrant_client = qdrant_client
        self.settings = settings
        self.remote_enabled = qdrant_client.ping()
        self.remote_vector_size: int | None = None
        self._fallback_index: LocalVectorIndex | None = None
        self.backend_name = "qdrant-remote" if self.remote_enabled else "local-vector"

    def search(
        self,
        query_text: str,
        *,
        top_k: int = 20,
        chapter_filter: str | None = None,
        object_types: list[str] | None = None,
    ) -> list[SearchHit]:
        if not self.remote_enabled:
            return self._fallback().search(
                query_text,
                top_k=top_k,
                chapter_filter=chapter_filter,
                object_types=object_types,
            )

        query_vector = self.embedder.transform_query(query_text)
        if self.embedder.strategy == "lexical-ngram" or isinstance(query_vector, tuple):
            self.last_error = self.embedder.last_error or "embedding model unavailable for remote search"
            self.remote_enabled = False
            self.backend_name = "local-vector"
            return self._fallback().search(
                query_text,
                top_k=top_k,
                chapter_filter=chapter_filter,
                object_types=object_types,
            )

        vector = np.asarray(query_vector)[0]
        try:
            if self.remote_vector_size is None:
                self.remote_vector_size = self.qdrant_client.vector_size()
            if self.remote_vector_size and len(vector) != self.remote_vector_size:
                raise ValueError(
                    f"Qdrant collection 维度为 {self.remote_vector_size}，当前模型输出维度为 {len(vector)}。"
                )
            raw_hits = self.qdrant_client.search(
                vector.tolist(),
                limit=max(self.settings.qdrant_prefetch_limit, top_k * 2),
            )
        except Exception as exc:
            self.last_error = str(exc)
            self.remote_enabled = False
            self.backend_name = "local-vector"
            return self._fallback().search(
                query_text,
                top_k=top_k,
                chapter_filter=chapter_filter,
                object_types=object_types,
            )

        filtered: list[SearchHit] = []
        for hit in raw_hits:
            payload = hit.get("payload") or {}
            object_id = payload.get("object_id")
            if not object_id or object_id not in self.graph_store.objects:
                continue
            obj = self.graph_store.objects[object_id]
            if chapter_filter and obj.chapter_id != chapter_filter:
                continue
            if object_types and obj.object_type not in object_types:
                continue
            score = self._adjust_score(query_text, obj, float(hit.get("score", 0.0)))
            filtered.append(SearchHit(object_id=object_id, score=score))
            if len(filtered) >= top_k:
                break

        if filtered:
            self.backend_name = "qdrant-remote"
            return filtered
        return self._fallback().search(
            query_text,
            top_k=top_k,
            chapter_filter=chapter_filter,
            object_types=object_types,
        )

    def _fallback(self) -> LocalVectorIndex:
        if self._fallback_index is None:
            self._fallback_index = LocalVectorIndex(self.graph_store, self.embedder)
        self.backend_name = self._fallback_index.backend_name
        return self._fallback_index


class RetrievalService:
    def __init__(self, graph_store: LocalGraphStore, vector_index: VectorIndexBase, reranker: RerankerBackend, settings: Settings):
        self.graph_store = graph_store
        self.vector_index = vector_index
        self.reranker = reranker
        self.settings = settings

    def search(
        self,
        query_text: str,
        *,
        chapter_filter: str | None = None,
        object_types: list[str] | None = None,
    ) -> dict[str, Any]:
        initial_hits = self.vector_index.search(
            query_text,
            top_k=20,
            chapter_filter=chapter_filter,
            object_types=object_types,
        )
        candidate_payloads = []
        for hit in initial_hits[: self.settings.rerank_top_k]:
            payload = self.graph_store.serialize_object(hit.object_id, hit.score)
            candidate_payloads.append(payload)
        reranked = self.reranker.rerank(query_text, candidate_payloads)
        top_objects = reranked[: self.settings.final_top_k]
        seed_ids = [item["object_id"] for item in top_objects]
        return {
            "query_text": query_text,
            "top_objects": top_objects,
            "graph_context": self.graph_store.expand_context(seed_ids),
            "evidence_paths": self.graph_store.evidence_paths(seed_ids),
            "backend": {
                "embedding": self.vector_index.embedder.strategy,
                "reranker": self.reranker.strategy,
                "vector_index": self.vector_index.backend_name,
                "graph": getattr(self.graph_store, "backend_name", "local-jsonl"),
                "embedding_error": self.vector_index.embedder.last_error,
                "reranker_error": self.reranker.last_error,
                "vector_error": self.vector_index.last_error,
                "graph_error": getattr(self.graph_store, "last_error", ""),
            },
        }
