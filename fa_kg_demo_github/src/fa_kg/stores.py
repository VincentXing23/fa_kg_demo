from __future__ import annotations

from collections import defaultdict
import hashlib
import json
from typing import Any

import requests

from .dataset_builder import load_jsonl
from .settings import Settings
from .types import KGEdge, KGObject


class LocalGraphStore:
    def __init__(self, objects: list[KGObject], edges: list[KGEdge]):
        self.objects = {obj.object_id: obj for obj in objects}
        self.edges = edges
        self.backend_name = "local-jsonl"
        self.last_error = ""
        self.outgoing: dict[str, list[KGEdge]] = defaultdict(list)
        self.incoming: dict[str, list[KGEdge]] = defaultdict(list)
        for edge in edges:
            self.outgoing[edge.source_id].append(edge)
            self.incoming[edge.target_id].append(edge)

    @classmethod
    def from_settings(cls, settings: Settings) -> "LocalGraphStore":
        objects = [KGObject(**row) for row in load_jsonl(settings.objects_path)]
        edges = [KGEdge(**row) for row in load_jsonl(settings.edges_path)]
        return cls(objects, edges)

    def get_object(self, object_id: str) -> KGObject | None:
        return self.objects.get(object_id)

    def serialize_object(self, object_id: str, score: float | None = None) -> dict[str, Any]:
        obj = self.objects[object_id]
        payload = obj.to_dict()
        payload["snippet"] = payload["content_normalized"][:220]
        if score is not None:
            payload["score"] = round(float(score), 4)
        return payload

    def expand_context(self, seed_ids: list[str]) -> dict[str, Any]:
        seen_nodes: set[str] = set(seed_ids)
        seen_edges: dict[tuple[str, str, str], KGEdge] = {}

        for seed_id in seed_ids:
            seed = self.objects[seed_id]
            outgoing = list(self.outgoing.get(seed_id, []))
            incoming = list(self.incoming.get(seed_id, []))
            for edge in outgoing + incoming:
                self._collect_edge(edge, seen_nodes, seen_edges)
            if seed.object_type in {"Question", "Theorem", "Example"}:
                for edge in outgoing:
                    if edge.relation_type in {"TESTS", "USES"}:
                        for nested in self.outgoing.get(edge.target_id, []):
                            if nested.relation_type in {"DEPENDS_ON", "RELATED_TO"}:
                                self._collect_edge(nested, seen_nodes, seen_edges)

        nodes = [self._graph_node(node_id) for node_id in sorted(seen_nodes)]
        edges = [self._graph_edge(edge) for edge in seen_edges.values()]
        return {"nodes": nodes, "edges": edges}

    def evidence_paths(self, seed_ids: list[str]) -> list[str]:
        paths: list[str] = []
        for seed_id in seed_ids:
            seed = self.objects[seed_id]
            if seed.object_type == "KnowledgePoint":
                for edge in self.outgoing.get(seed_id, []):
                    if edge.relation_type in {"DEPENDS_ON", "RELATED_TO"}:
                        target = self.objects[edge.target_id]
                        paths.append(f"{seed.title} --{edge.relation_type}--> {target.title}")
            elif seed.object_type in {"Theorem", "Example"}:
                for edge in self.outgoing.get(seed_id, []):
                    if edge.relation_type == "USES":
                        target = self.objects[edge.target_id]
                        path = f"{seed.title} --USES--> {target.title}"
                        deps = [dep for dep in self.outgoing.get(target.object_id, []) if dep.relation_type == "DEPENDS_ON"]
                        if deps:
                            dep_target = self.objects[deps[0].target_id]
                            path += f" --DEPENDS_ON--> {dep_target.title}"
                        paths.append(path)
            elif seed.object_type == "Question":
                for edge in self.outgoing.get(seed_id, []):
                    if edge.relation_type == "TESTS":
                        target = self.objects[edge.target_id]
                        path = f"{seed.title} --TESTS--> {target.title}"
                        deps = [dep for dep in self.outgoing.get(target.object_id, []) if dep.relation_type == "DEPENDS_ON"]
                        if deps:
                            dep_target = self.objects[deps[0].target_id]
                            path += f" --DEPENDS_ON--> {dep_target.title}"
                        paths.append(path)
        return paths[:12]

    def related_objects(self, object_id: str) -> list[dict[str, Any]]:
        related_ids = []
        for edge in self.outgoing.get(object_id, []) + self.incoming.get(object_id, []):
            if edge.source_id != object_id:
                related_ids.append(edge.source_id)
            if edge.target_id != object_id:
                related_ids.append(edge.target_id)
        deduped = []
        seen: set[str] = set()
        for related_id in related_ids:
            if related_id == object_id or related_id in seen:
                continue
            seen.add(related_id)
            deduped.append(self.serialize_object(related_id))
        return deduped[:12]

    def _collect_edge(
        self,
        edge: KGEdge,
        seen_nodes: set[str],
        seen_edges: dict[tuple[str, str, str], KGEdge],
    ) -> None:
        seen_nodes.add(edge.source_id)
        seen_nodes.add(edge.target_id)
        seen_edges[(edge.source_id, edge.target_id, edge.relation_type)] = edge

    def _graph_node(self, object_id: str) -> dict[str, Any]:
        obj = self.objects[object_id]
        return {
            "id": obj.object_id,
            "label": obj.title,
            "type": obj.object_type,
            "chapter_name": obj.chapter_name,
        }

    def _graph_edge(self, edge: KGEdge) -> dict[str, Any]:
        return {
            "source": edge.source_id,
            "target": edge.target_id,
            "type": edge.relation_type,
            "detail": edge.relation_detail,
        }


class Neo4jSyncClient:
    def __init__(self, settings: Settings):
        self.settings = settings
        self.endpoint = f"{settings.neo4j_url}/db/{settings.neo4j_database}/tx/commit"
        self.auth = (settings.neo4j_user, settings.neo4j_password)

    def ping(self) -> bool:
        try:
            response = requests.get(self.settings.neo4j_url, timeout=3)
            return response.status_code in {200, 401}
        except requests.RequestException:
            return False

    def run_query(self, statement: str, parameters: dict[str, Any] | None = None) -> list[dict[str, Any]]:
        payload = {"statements": [{"statement": statement, "parameters": parameters or {}}]}
        response = requests.post(self.endpoint, auth=self.auth, json=payload, timeout=30)
        response.raise_for_status()
        result = response.json()
        if result.get("errors"):
            raise RuntimeError(json.dumps(result["errors"], ensure_ascii=False))
        rows = []
        for query_result in result.get("results", []):
            columns = query_result.get("columns", [])
            for item in query_result.get("data", []):
                rows.append(dict(zip(columns, item.get("row", []))))
        return rows

    def fetch_object_rows(self, object_ids: list[str]) -> dict[str, dict[str, Any]]:
        if not object_ids:
            return {}
        rows = self.run_query(
            """
            UNWIND $object_ids AS object_id
            MATCH (n {object_id: object_id})
            RETURN n.object_id AS object_id, labels(n)[0] AS object_type, properties(n) AS props
            """,
            {"object_ids": object_ids},
        )
        objects: dict[str, dict[str, Any]] = {}
        for row in rows:
            props = dict(row.get("props") or {})
            props["object_id"] = row["object_id"]
            props.setdefault("object_type", row.get("object_type", ""))
            metadata_json = props.pop("metadata_json", "")
            if metadata_json and "metadata" not in props:
                try:
                    props["metadata"] = json.loads(metadata_json)
                except json.JSONDecodeError:
                    props["metadata"] = {"raw": metadata_json}
            objects[row["object_id"]] = props
        return objects

    def related_object_ids(self, object_id: str, limit: int = 12) -> list[str]:
        rows = self.run_query(
            """
            MATCH (n {object_id: $object_id})-[r]-(m)
            RETURN DISTINCT m.object_id AS object_id
            LIMIT $limit
            """,
            {"object_id": object_id, "limit": limit},
        )
        return [row["object_id"] for row in rows if row.get("object_id")]

    def expand_context(self, seed_ids: list[str]) -> dict[str, Any]:
        if not seed_ids:
            return {"nodes": [], "edges": []}

        first_hop_rows = self.run_query(
            """
            UNWIND $seed_ids AS seed_id
            MATCH (seed {object_id: seed_id})-[r]-(neighbor)
            RETURN DISTINCT
              startNode(r).object_id AS source_id,
              endNode(r).object_id AS target_id,
              type(r) AS relation_type,
              coalesce(r.relation_detail, '') AS relation_detail
            """,
            {"seed_ids": seed_ids},
        )
        second_hop_rows = self.run_query(
            """
            UNWIND $seed_ids AS seed_id
            MATCH (seed {object_id: seed_id})
            WHERE labels(seed)[0] IN ['Question', 'Theorem', 'Example']
            MATCH (seed)-[:TESTS|USES]->(middle)-[r:DEPENDS_ON|RELATED_TO]->(neighbor)
            RETURN DISTINCT
              startNode(r).object_id AS source_id,
              endNode(r).object_id AS target_id,
              type(r) AS relation_type,
              coalesce(r.relation_detail, '') AS relation_detail
            """,
            {"seed_ids": seed_ids},
        )

        edge_map: dict[tuple[str, str, str], dict[str, Any]] = {}
        for row in first_hop_rows + second_hop_rows:
            key = (row["source_id"], row["target_id"], row["relation_type"])
            edge_map[key] = {
                "source": row["source_id"],
                "target": row["target_id"],
                "type": row["relation_type"],
                "detail": row.get("relation_detail", ""),
            }

        node_ids = set(seed_ids)
        for edge in edge_map.values():
            node_ids.add(edge["source"])
            node_ids.add(edge["target"])
        object_rows = self.fetch_object_rows(sorted(node_ids))
        nodes = []
        for object_id in sorted(object_rows):
            row = object_rows[object_id]
            nodes.append(
                {
                    "id": object_id,
                    "label": row.get("title", object_id),
                    "type": row.get("object_type", ""),
                    "chapter_name": row.get("chapter_name", ""),
                }
            )
        return {"nodes": nodes, "edges": list(edge_map.values())}

    def sync(self, objects: list[KGObject], edges: list[KGEdge]) -> None:
        labels = sorted({obj.object_type for obj in objects})
        for label in labels:
            self._commit(
                f"CREATE CONSTRAINT {label.lower()}_object_id IF NOT EXISTS FOR (n:{label}) REQUIRE n.object_id IS UNIQUE"
            )
        grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for obj in objects:
            grouped[obj.object_type].append(self._prepare_neo4j_record(obj.to_dict()))
        for label, rows in grouped.items():
            self._commit(
                f"""
                UNWIND $rows AS row
                MERGE (n:{label} {{object_id: row.object_id}})
                SET n += row
                """,
                {"rows": rows},
            )
        edge_groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for edge in edges:
            edge_groups[edge.relation_type].append(self._prepare_neo4j_record(edge.to_dict()))
        for relation_type, rows in edge_groups.items():
            self._commit(
                f"""
                UNWIND $rows AS row
                MATCH (s {{object_id: row.source_id}})
                MATCH (t {{object_id: row.target_id}})
                MERGE (s)-[r:{relation_type}]->(t)
                SET r += row
                """,
                {"rows": rows},
            )

    def _commit(self, statement: str, parameters: dict[str, Any] | None = None) -> None:
        self.run_query(statement, parameters)

    def _prepare_neo4j_record(self, record: dict[str, Any]) -> dict[str, Any]:
        prepared = dict(record)
        metadata = prepared.pop("metadata", None)
        if metadata:
            prepared["metadata_json"] = json.dumps(metadata, ensure_ascii=False)
        return prepared


class QdrantSyncClient:
    def __init__(self, settings: Settings):
        self.settings = settings
        self.base_url = settings.qdrant_url.rstrip("/")

    def ping(self) -> bool:
        try:
            response = requests.get(f"{self.base_url}/collections", timeout=3)
            return response.ok
        except requests.RequestException:
            return False

    def collection_info(self) -> dict[str, Any]:
        response = requests.get(
            f"{self.base_url}/collections/{self.settings.qdrant_collection}",
            timeout=10,
        )
        response.raise_for_status()
        return response.json()

    def vector_size(self) -> int | None:
        info = self.collection_info().get("result", {})
        vectors = ((info.get("config") or {}).get("params") or {}).get("vectors")
        if isinstance(vectors, dict):
            size = vectors.get("size")
            return int(size) if size is not None else None
        return None

    def recreate_collection(self, size: int = 1024) -> None:
        delete_response = requests.delete(
            f"{self.base_url}/collections/{self.settings.qdrant_collection}",
            timeout=30,
        )
        if delete_response.status_code not in {200, 404}:
            delete_response.raise_for_status()
        response = requests.put(
            f"{self.base_url}/collections/{self.settings.qdrant_collection}",
            json={"vectors": {"size": size, "distance": "Cosine"}},
            timeout=30,
        )
        response.raise_for_status()

    def upsert(self, points: list[dict[str, Any]]) -> None:
        response = requests.put(
            f"{self.base_url}/collections/{self.settings.qdrant_collection}/points",
            json={"points": points},
            timeout=60,
        )
        response.raise_for_status()

    def search(self, vector: list[float], limit: int = 20) -> list[dict[str, Any]]:
        response = requests.post(
            f"{self.base_url}/collections/{self.settings.qdrant_collection}/points/search",
            json={
                "vector": vector,
                "limit": limit,
                "with_payload": True,
                "with_vector": False,
            },
            timeout=30,
        )
        response.raise_for_status()
        return response.json().get("result", [])


class HybridGraphStore:
    def __init__(self, local_store: LocalGraphStore, neo4j_client: Neo4jSyncClient | None = None):
        self.local_store = local_store
        self.neo4j_client = neo4j_client if neo4j_client and neo4j_client.ping() else None
        self.backend_name = "neo4j-remote" if self.neo4j_client else local_store.backend_name
        self.last_error = ""
        self.objects = local_store.objects

    def get_object(self, object_id: str) -> KGObject | None:
        return self.local_store.get_object(object_id)

    def serialize_object(self, object_id: str, score: float | None = None) -> dict[str, Any]:
        return self.local_store.serialize_object(object_id, score)

    def expand_context(self, seed_ids: list[str]) -> dict[str, Any]:
        if self.neo4j_client:
            try:
                return self.neo4j_client.expand_context(seed_ids)
            except Exception as exc:
                self.last_error = str(exc)
                self.backend_name = self.local_store.backend_name
        return self.local_store.expand_context(seed_ids)

    def evidence_paths(self, seed_ids: list[str]) -> list[str]:
        return self.local_store.evidence_paths(seed_ids)

    def related_objects(self, object_id: str) -> list[dict[str, Any]]:
        if self.neo4j_client:
            try:
                related_ids = self.neo4j_client.related_object_ids(object_id)
                related = []
                for related_id in related_ids:
                    if related_id in self.local_store.objects:
                        related.append(self.local_store.serialize_object(related_id))
                return related[:12]
            except Exception as exc:
                self.last_error = str(exc)
                self.backend_name = self.local_store.backend_name
        return self.local_store.related_objects(object_id)


def stable_qdrant_point_id(object_id: str) -> int:
    digest = hashlib.blake2b(object_id.encode("utf-8"), digest_size=8).digest()
    return int.from_bytes(digest, byteorder="big", signed=False)
