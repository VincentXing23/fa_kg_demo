from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass(slots=True)
class KGObject:
    object_id: str
    object_type: str
    title: str
    chapter_id: str
    chapter_name: str
    aliases: list[str] = field(default_factory=list)
    keywords: list[str] = field(default_factory=list)
    difficulty: str = "core"
    source_ref: str = ""
    prerequisites: list[str] = field(default_factory=list)
    content: str = ""
    content_normalized: str = ""
    status: str = "draft"
    definition: str = ""
    intuitive_explanation: str = ""
    statement: str = ""
    conditions: str = ""
    conclusion: str = ""
    proof_sketch: str = ""
    problem: str = ""
    solution_outline: str = ""
    question_text: str = ""
    question_level: str = ""
    expected_targets: list[str] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class KGEdge:
    source_id: str
    target_id: str
    relation_type: str
    relation_detail: str = ""
    source_ref: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

