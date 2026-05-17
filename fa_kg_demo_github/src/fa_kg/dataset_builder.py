from __future__ import annotations

from bisect import bisect_right
from collections import Counter, defaultdict
from dataclasses import asdict
import csv
import json
import re
from pathlib import Path
from typing import Any
import zipfile
import xml.etree.ElementTree as ET

from .normalization import (
    alias_candidates,
    build_content_normalized,
    build_keywords,
    clean_whitespace,
    compact_excerpt,
    strip_latex,
    unique_keep_order,
)
from .settings import Settings
from .types import KGEdge, KGObject


CHAPTERS: list[dict[str, Any]] = [
    {
        "id": "CH00",
        "name": "预备知识",
        "hours": 0,
        "summary": "包含微积分、线性代数、实变函数、点集拓扑与选择公理，为后续距离空间、赋范空间与 Hilbert 空间的学习提供先修基础。",
    },
    {
        "id": "CH01",
        "name": "距离空间与拓扑空间",
        "hours": 12,
        "summary": "围绕距离空间、收敛、连续、完备性、压缩映像与紧性展开，建立泛函分析最基础的空间视角与工具链。",
    },
    {
        "id": "CH02",
        "name": "赋范线性空间",
        "hours": 12,
        "summary": "聚焦赋范空间的例子、基本概念、基、有限维性质、凸集和不动点定理，承接距离空间并引向 Banach 空间分析。",
    },
    {
        "id": "CH03",
        "name": "内积空间与 Hilbert 空间基础",
        "hours": 12,
        "summary": "围绕内积、正交性、正交分解、正交系与投影定理，构建 Hilbert 空间几何图景与最佳逼近视角。",
    },
]


CHAPTER_KNOWLEDGE_POINTS: dict[str, list[str]] = {
    "CH00": ["微积分", "线性代数", "实变函数", "点集拓扑", "选择公理"],
    "CH01": [
        "距离空间的例子",
        "距离空间的基本概念",
        "距离空间的拓扑",
        "距离空间的完备性",
        "距离空间的紧性",
        "压缩映像原理",
        "Bairé纲定理",
        "Arzelà-Ascoli定理",
    ],
    "CH02": [
        "赋范空间的例子",
        "赋范空间的基本概念",
        "赋范空间的基",
        "有限维赋范空间",
        "凸集与不动点定理",
        "Riesz引理",
    ],
    "CH03": [
        "内积空间的例子",
        "内积空间基本概念",
        "正交性与正交系",
        "Hilbert空间中的投影定理",
    ],
}


CHAPTER_ID_TO_NUMBER = {chapter["id"]: int(chapter["id"][-2:]) for chapter in CHAPTERS}


LATEX_CHAPTER_MAP = {
    "距离空间与拓扑空间": "CH01",
    "赋范线性空间": "CH02",
    "内积空间": "CH03",
}


LATEX_CHAPTER_LINE_RANGES = {
    "距离空间与拓扑空间": (139, 778),
    "赋范线性空间": (779, 1727),
    "内积空间": (3297, 3936),
}


CONTEXT_TO_KNOWLEDGE: dict[str, list[str]] = {
    "距离空间的基本概念": ["距离空间的基本概念", "距离空间的例子"],
    "距离空间中的极限": ["距离空间的拓扑"],
    "距离空间的连续映射": ["距离空间的拓扑"],
    "距离空间的拓扑": ["距离空间的拓扑"],
    "距离空间的完备性": ["距离空间的完备性"],
    "压缩映射定理": ["压缩映像原理"],
    "紧性": ["距离空间的紧性"],
    "列紧性": ["Arzelà-Ascoli定理", "距离空间的紧性"],
    "赋范线性空间基本概念": ["赋范空间的基本概念", "赋范空间的例子"],
    "赋范线性空间进一步的例子和性质": ["赋范空间的例子", "有限维赋范空间"],
    "赋范线性空间的基": ["赋范空间的基"],
    "无穷维情形": ["赋范空间的基"],
    "等价范数": ["有限维赋范空间"],
    "凸集的定义与性质": ["凸集与不动点定理"],
    "Brouwer 与 Schauder 不动点定理": ["凸集与不动点定理"],
    "内积空间定义": ["内积空间基本概念", "内积空间的例子"],
    "几何性质与重构定理": ["内积空间基本概念"],
    "正交性": ["正交性与正交系"],
    "正交分解": ["正交性与正交系", "Hilbert空间中的投影定理"],
    "正交系": ["正交性与正交系"],
    "Riesz表示定理": ["内积空间基本概念", "Hilbert空间中的投影定理"],
    "应用": ["Hilbert空间中的投影定理"],
}


DEMO_QUERY_SEEDS: list[dict[str, Any]] = [
    {"text": "什么是距离空间？", "targets": ["距离空间的基本概念"], "chapter_id": "CH01"},
    {"text": "压缩映像原理为什么能保证不动点存在唯一？", "targets": ["压缩映像原理"], "chapter_id": "CH01"},
    {"text": "Baire 纲定理在完备距离空间中说明了什么？", "targets": ["Bairé纲定理"], "chapter_id": "CH01"},
    {"text": "如何区分赋范空间的基和有限维向量空间的基？", "targets": ["赋范空间的基", "有限维赋范空间"], "chapter_id": "CH02"},
    {"text": "Riesz 引理如何揭示无限维赋范空间的几何特征？", "targets": ["Riesz引理"], "chapter_id": "CH02"},
    {"text": "内积为什么能够诱导范数？", "targets": ["内积空间基本概念"], "chapter_id": "CH03"},
    {"text": "正交分解与 Hilbert 空间投影定理是什么关系？", "targets": ["正交性与正交系", "Hilbert空间中的投影定理"], "chapter_id": "CH03"},
]


DEMO_QUERY_EVAL: list[dict[str, Any]] = [
    {"query_text": "什么是距离空间？", "expected_titles": ["距离空间的基本概念"], "chapter_filter": "CH01"},
    {"query_text": "如何判断距离空间是否完备？", "expected_titles": ["距离空间的完备性"], "chapter_filter": "CH01"},
    {"query_text": "压缩映像原理在积分方程中有什么作用？", "expected_titles": ["压缩映像原理"], "chapter_filter": "CH01"},
    {"query_text": "为什么列紧性和 Arzela-Ascoli 定理有关？", "expected_titles": ["Arzelà-Ascoli定理"], "chapter_filter": "CH01"},
    {"query_text": "赋范空间的基与有限维情形有什么不同？", "expected_titles": ["赋范空间的基"], "chapter_filter": "CH02"},
    {"query_text": "Riesz 引理说明了什么几何现象？", "expected_titles": ["Riesz引理"], "chapter_filter": "CH02"},
    {"query_text": "凸集与不动点定理如何联系？", "expected_titles": ["凸集与不动点定理"], "chapter_filter": "CH02"},
    {"query_text": "内积为什么可以诱导范数？", "expected_titles": ["内积空间基本概念"], "chapter_filter": "CH03"},
    {"query_text": "什么是正交分解？", "expected_titles": ["正交性与正交系"], "chapter_filter": "CH03"},
    {"query_text": "Hilbert 空间中的投影定理如何解释最佳逼近？", "expected_titles": ["Hilbert空间中的投影定理"], "chapter_filter": "CH03"},
]


QUESTION_COLUMNS = [
    ("global", "全局层问题\n（对于课程角度提出，可自定义补充，需审核）"),
    ("concept", "概念层问题\n（对于章节角度提出，可自定义补充）"),
    ("method", "方法层问题\n（对于章节下属内容分解，可自定义补充）"),
]


EXCEL_NS = {
    "a": "http://schemas.openxmlformats.org/spreadsheetml/2006/main",
    "r": "http://schemas.openxmlformats.org/officeDocument/2006/relationships",
}


def chapter_id_for_knowledge(title: str) -> str | None:
    for chapter_id, names in CHAPTER_KNOWLEDGE_POINTS.items():
        if title in names:
            return chapter_id
    return None


def object_id(prefix: str, chapter_id: str, counter: int) -> str:
    return f"{prefix}{CHAPTER_ID_TO_NUMBER[chapter_id]:02d}_{counter:03d}"


class DatasetBuilder:
    def __init__(self, settings: Settings):
        self.settings = settings
        self.objects: dict[str, KGObject] = {}
        self.edges: list[KGEdge] = []
        self.title_to_id: dict[str, str] = {}
        self.chapter_lookup = {chapter["id"]: chapter for chapter in CHAPTERS}
        self.counters: defaultdict[str, int] = defaultdict(int)
        self.summary: dict[str, Any] = {}

    def build(self) -> dict[str, Any]:
        self.settings.processed_dir.mkdir(parents=True, exist_ok=True)
        self._create_chapter_objects()
        self._load_knowledge_points()
        self._load_relations()
        self._parse_latex_objects()
        self._load_question_graph()
        self._seed_demo_questions()
        self._attach_belongs_to()
        self._finalize_objects()
        demo_queries = self._build_demo_queries()
        review_rows = self._build_review_rows()
        summary = self._build_summary()
        return {
            "objects": list(self.objects.values()),
            "edges": self.edges,
            "review_rows": review_rows,
            "demo_queries": demo_queries,
            "summary": summary,
        }

    def write(self) -> dict[str, Any]:
        artifacts = self.build()
        self._write_jsonl(self.settings.objects_path, artifacts["objects"])
        self._write_jsonl(self.settings.edges_path, artifacts["edges"])
        self._write_review(self.settings.review_path, artifacts["review_rows"])
        self.settings.demo_queries_path.write_text(
            json.dumps(artifacts["demo_queries"], ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        self.settings.summary_path.write_text(
            json.dumps(artifacts["summary"], ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        return artifacts

    def _create_chapter_objects(self) -> None:
        for chapter in CHAPTERS:
            obj = KGObject(
                object_id=chapter["id"],
                object_type="Chapter",
                title=chapter["name"],
                chapter_id=chapter["id"],
                chapter_name=chapter["name"],
                aliases=[chapter["name"]],
                keywords=[chapter["name"], "章节"],
                difficulty="overview",
                source_ref="01-课程概述.xlsx",
                content=chapter["summary"],
                content_normalized=build_content_normalized(
                    title=chapter["name"],
                    aliases=[chapter["name"]],
                    chapter_name=chapter["name"],
                    object_type="Chapter",
                    prerequisites=[],
                    core_text=chapter["summary"],
                    keywords=[chapter["name"], "章节"],
                    usage="作为知识点、定理、例题和问题对象的章节归属入口。",
                ),
                status="reviewed",
                metadata={"hours": chapter["hours"]},
            )
            self.objects[obj.object_id] = obj
            self.title_to_id[obj.title] = obj.object_id

    def _load_knowledge_points(self) -> None:
        path = self.settings.excel_dir / "知识点清单（已批注重难点）.xlsx"
        current_unit = ""
        chapter_counters: defaultdict[str, int] = defaultdict(int)

        for row_index, row in enumerate(read_excel_records(path, "Sheet1")):
            if row.get("知识单元"):
                current_unit = str(row["知识单元"]).strip()
            title = str(row.get("知识点名称", "")).strip()
            if not title:
                continue
            chapter_id = chapter_id_for_knowledge(title)
            if not chapter_id:
                continue
            chapter_counters[chapter_id] += 1
            obj_id = object_id("KP", chapter_id, chapter_counters[chapter_id])
            chapter_name = self.chapter_lookup[chapter_id]["name"]
            aliases = alias_candidates(title)
            difficulty = "advanced" if str(row.get("难点", "")).strip() == "1" else "core" if str(row.get("重点", "")).strip() == "1" else "normal"
            intuitive = f"该知识点属于“{current_unit}”单元，是 {chapter_name} 的核心节点。"
            obj = KGObject(
                object_id=obj_id,
                object_type="KnowledgePoint",
                title=title,
                chapter_id=chapter_id,
                chapter_name=chapter_name,
                aliases=aliases,
                keywords=build_keywords(title, chapter_name, aliases, [current_unit]),
                difficulty=difficulty,
                source_ref=f"{path.name}#Sheet1:{row_index + 2}",
                content=intuitive,
                status="reviewed",
                intuitive_explanation=intuitive,
                metadata={
                    "knowledge_unit": current_unit,
                    "is_exam_exempt": str(row.get("是否免考", "")).strip(),
                    "is_key": str(row.get("重点", "")).strip() == "1",
                    "is_difficult": str(row.get("难点", "")).strip() == "1",
                    "is_optional": str(row.get("选学", "")).strip() == "1",
                },
            )
            self.objects[obj_id] = obj
            self.title_to_id[title] = obj_id

    def _load_relations(self) -> None:
        path = self.settings.excel_dir / "05-知识关系（已审核暂无修改）.xlsx"
        relation_map = {"依赖": "DEPENDS_ON", "递进": "RELATED_TO", "属种": "RELATED_TO", "应用": "RELATED_TO"}
        for row_index, row in enumerate(read_excel_records(path, "课程知识关系（待审核）")):
            source_title = str(row.get("知识点1", "")).strip()
            target_title = str(row.get("知识点2", "")).strip()
            relation_detail = str(row.get("知识关系", "")).strip()
            source_id = self.title_to_id.get(source_title)
            target_id = self.title_to_id.get(target_title)
            if not source_id or not target_id:
                continue
            self.edges.append(
                KGEdge(
                    source_id=source_id,
                    target_id=target_id,
                    relation_type=relation_map.get(relation_detail, "RELATED_TO"),
                    relation_detail=relation_detail,
                    source_ref=f"{path.name}#课程知识关系（待审核）:{row_index + 2}",
                )
            )

    def _parse_latex_objects(self) -> None:
        text = self.settings.latex_path.read_text(encoding="utf-8")
        theorem_counters: defaultdict[str, int] = defaultdict(int)
        example_counters: defaultdict[str, int] = defaultdict(int)
        definitions_by_kp: defaultdict[str, list[str]] = defaultdict(list)
        lines = text.splitlines()

        for chapter_title, chapter_id in LATEX_CHAPTER_MAP.items():
            start, end = LATEX_CHAPTER_LINE_RANGES[chapter_title]
            segment = "\n".join(lines[start - 1 : end])
            for entry in self._iter_latex_entries(segment, line_offset=start - 1):
                context_targets = self._context_targets(entry["subsection"], entry["section"])
                target_ids = [self.title_to_id[name] for name in context_targets if name in self.title_to_id]
                clean_body = compact_excerpt(entry["body"], limit=600)

                if entry["macro"] == "defn":
                    for target_name in context_targets[:1]:
                        target_id = self.title_to_id.get(target_name)
                        if target_id:
                            definitions_by_kp[target_id].append(clean_body)
                    continue

                if entry["macro"] in {"thm", "lem", "prop"}:
                    theorem_counters[chapter_id] += 1
                    title = entry["title"] or f"{entry['section'] or chapter_title}定理{theorem_counters[chapter_id]}"
                    obj_id = object_id("TH", chapter_id, theorem_counters[chapter_id])
                    aliases = alias_candidates(title)
                    chapter_name = self.chapter_lookup[chapter_id]["name"]
                    theorem = KGObject(
                        object_id=obj_id,
                        object_type="Theorem",
                        title=title,
                        chapter_id=chapter_id,
                        chapter_name=chapter_name,
                        aliases=aliases,
                        keywords=build_keywords(title, chapter_name, aliases, context_targets),
                        difficulty="core",
                        source_ref=f"{self.settings.latex_path.name}#L{entry['line']}",
                        content=clean_body,
                        statement=clean_body,
                        status="draft",
                        metadata={
                            "section": entry["section"],
                            "subsection": entry["subsection"],
                            "macro": entry["macro"],
                        },
                    )
                    self.objects[obj_id] = theorem
                    for target_id in target_ids:
                        self.edges.append(
                            KGEdge(
                                source_id=obj_id,
                                target_id=target_id,
                                relation_type="USES",
                                relation_detail="latex_context",
                                source_ref=theorem.source_ref,
                            )
                        )
                    continue

                if entry["macro"] == "ex":
                    example_counters[chapter_id] += 1
                    chapter_name = self.chapter_lookup[chapter_id]["name"]
                    title = self._derive_example_title(entry, chapter_name, example_counters[chapter_id])
                    obj_id = object_id("EX", chapter_id, example_counters[chapter_id])
                    aliases = alias_candidates(title)
                    example = KGObject(
                        object_id=obj_id,
                        object_type="Example",
                        title=title,
                        chapter_id=chapter_id,
                        chapter_name=chapter_name,
                        aliases=aliases,
                        keywords=build_keywords(title, chapter_name, aliases, context_targets),
                        difficulty="core",
                        source_ref=f"{self.settings.latex_path.name}#L{entry['line']}",
                        content=clean_body,
                        problem=clean_body,
                        solution_outline="本例题由讲义自动抽取，展示该小节中的典型构造、定义验证或结论应用。",
                        status="draft",
                        metadata={"section": entry["section"], "subsection": entry["subsection"]},
                    )
                    self.objects[obj_id] = example
                    for target_id in target_ids:
                        self.edges.append(
                            KGEdge(
                                source_id=obj_id,
                                target_id=target_id,
                                relation_type="USES",
                                relation_detail="latex_context",
                                source_ref=example.source_ref,
                            )
                        )

        for kp_id, definitions in definitions_by_kp.items():
            obj = self.objects[kp_id]
            obj.definition = clean_whitespace(" ".join(definitions))
            obj.content = obj.definition or obj.content

    def _load_question_graph(self) -> None:
        path = self.settings.excel_dir / "04-问题图谱（已审核暂无修改）.xlsx"
        chapter_counters: defaultdict[str, int] = defaultdict(int)
        for row_index, row in enumerate(read_excel_records(path, "问题图谱")):
            target_titles = self._split_targets(str(row.get("所关联知识点\n（参照Sheet2-知识点清单）共关联到 个知识点", "")))
            target_ids = [self.title_to_id[name] for name in target_titles if name in self.title_to_id]
            if not target_ids:
                continue
            chapter_id = self._pick_question_chapter(target_ids)
            chapter_name = self.chapter_lookup[chapter_id]["name"]
            for level, column_name in QUESTION_COLUMNS:
                text = clean_whitespace(str(row.get(column_name, "")))
                if not text:
                    continue
                chapter_counters[chapter_id] += 1
                obj_id = object_id("Q", chapter_id, chapter_counters[chapter_id])
                title = f"{chapter_name}{self._question_level_label(level)}问题{chapter_counters[chapter_id]:03d}"
                obj = KGObject(
                    object_id=obj_id,
                    object_type="Question",
                    title=title,
                    chapter_id=chapter_id,
                    chapter_name=chapter_name,
                    aliases=[title],
                    keywords=build_keywords(title, chapter_name, [title], target_titles),
                    difficulty="advanced",
                    source_ref=f"{path.name}#问题图谱:{row_index + 2}",
                    content=text,
                    question_text=text,
                    question_level=level,
                    expected_targets=target_ids,
                    status="reviewed",
                    metadata={"target_titles": target_titles},
                )
                self.objects[obj_id] = obj
                for target_id in target_ids:
                    self.edges.append(
                        KGEdge(
                            source_id=obj_id,
                            target_id=target_id,
                            relation_type="TESTS",
                            relation_detail=level,
                            source_ref=obj.source_ref,
                        )
                    )

    def _seed_demo_questions(self) -> None:
        chapter_counters: defaultdict[str, int] = defaultdict(int)
        for existing in self.objects.values():
            if existing.object_type == "Question":
                chapter_counters[existing.chapter_id] += 1
        for seed in DEMO_QUERY_SEEDS:
            chapter_id = seed["chapter_id"]
            chapter_counters[chapter_id] += 1
            target_ids = [self.title_to_id[target] for target in seed["targets"] if target in self.title_to_id]
            chapter_name = self.chapter_lookup[chapter_id]["name"]
            obj_id = object_id("Q", chapter_id, chapter_counters[chapter_id])
            title = f"{chapter_name}种子问题{chapter_counters[chapter_id]:03d}"
            obj = KGObject(
                object_id=obj_id,
                object_type="Question",
                title=title,
                chapter_id=chapter_id,
                chapter_name=chapter_name,
                aliases=[title],
                keywords=build_keywords(title, chapter_name, [title], seed["targets"]),
                difficulty="core",
                source_ref="demo_seed",
                content=seed["text"],
                question_text=seed["text"],
                question_level="demo",
                expected_targets=target_ids,
                status="seeded",
                metadata={"target_titles": seed["targets"]},
            )
            self.objects[obj_id] = obj
            for target_id in target_ids:
                self.edges.append(
                    KGEdge(
                        source_id=obj_id,
                        target_id=target_id,
                        relation_type="TESTS",
                        relation_detail="demo",
                        source_ref="demo_seed",
                    )
                )

    def _attach_belongs_to(self) -> None:
        for obj in self.objects.values():
            if obj.object_type == "Chapter":
                continue
            self.edges.append(
                KGEdge(
                    source_id=obj.object_id,
                    target_id=obj.chapter_id,
                    relation_type="BELONGS_TO",
                    relation_detail="chapter",
                    source_ref=obj.source_ref,
                )
            )

    def _finalize_objects(self) -> None:
        dep_map: defaultdict[str, list[str]] = defaultdict(list)
        for edge in self.edges:
            if edge.relation_type == "DEPENDS_ON" and edge.source_id in self.objects and edge.target_id in self.objects:
                dep_map[edge.source_id].append(self.objects[edge.target_id].title)

        for obj in self.objects.values():
            if obj.object_type == "Chapter":
                continue
            obj.prerequisites = unique_keep_order(dep_map.get(obj.object_id, []))
            aliases = unique_keep_order(obj.aliases or alias_candidates(obj.title))
            obj.aliases = aliases
            usage = self._usage_hint(obj)
            core_text = obj.content or obj.definition or obj.statement or obj.problem or obj.question_text
            obj.keywords = build_keywords(obj.title, obj.chapter_name, aliases, obj.prerequisites + obj.metadata.get("target_titles", []))
            obj.content_normalized = build_content_normalized(
                title=obj.title,
                aliases=aliases,
                chapter_name=obj.chapter_name,
                object_type=obj.object_type,
                prerequisites=obj.prerequisites,
                core_text=core_text,
                keywords=obj.keywords,
                usage=usage,
            )

    def _build_demo_queries(self) -> list[dict[str, Any]]:
        queries = []
        for item in DEMO_QUERY_EVAL:
            queries.append(
                {
                    **item,
                    "expected_object_ids": [self.title_to_id[title] for title in item["expected_titles"] if title in self.title_to_id],
                }
            )
        return queries

    def _build_review_rows(self) -> list[dict[str, Any]]:
        rows = []
        for obj in sorted(self.objects.values(), key=lambda item: item.object_id):
            if obj.object_type == "Chapter":
                continue
            rows.append(
                {
                    "object_id": obj.object_id,
                    "object_type": obj.object_type,
                    "title": obj.title,
                    "chapter_name": obj.chapter_name,
                    "aliases": " | ".join(obj.aliases),
                    "keywords": " | ".join(obj.keywords),
                    "prerequisites": " | ".join(obj.prerequisites),
                    "content_normalized": obj.content_normalized,
                    "status": obj.status,
                    "source_ref": obj.source_ref,
                }
            )
        return rows

    def _build_summary(self) -> dict[str, Any]:
        object_counts = Counter(obj.object_type for obj in self.objects.values())
        edge_counts = Counter(edge.relation_type for edge in self.edges)
        summary = {
            "object_counts": dict(object_counts),
            "edge_counts": dict(edge_counts),
            "total_objects": len(self.objects),
            "total_edges": len(self.edges),
            "chapters": [chapter["name"] for chapter in CHAPTERS],
        }
        self.summary = summary
        return summary

    def _iter_latex_entries(self, text: str, line_offset: int = 0):
        pattern = re.compile(r"\\(chapter|section|subsection|defn|thm|lem|prop|ex)\b")
        line_starts = [0]
        for match in re.finditer(r"\n", text):
            line_starts.append(match.end())
        context = {"chapter": "", "section": "", "subsection": ""}
        index = 0
        while True:
            match = pattern.search(text, index)
            if not match:
                break
            command = match.group(1)
            cursor = match.end()
            line_number = bisect_right(line_starts, match.start()) + line_offset
            if command in {"chapter", "section", "subsection"}:
                value, cursor = self._read_brace(text, cursor)
                context[command] = clean_whitespace(strip_latex(value))
                if command == "chapter":
                    context["section"] = ""
                    context["subsection"] = ""
                if command == "section":
                    context["subsection"] = ""
            elif command in {"defn", "thm", "lem"}:
                try:
                    title, cursor = self._read_brace(text, cursor)
                    body, cursor = self._read_brace(text, cursor)
                except ValueError:
                    index = match.end()
                    continue
                yield {
                    "macro": command,
                    "title": clean_whitespace(strip_latex(title)),
                    "body": body,
                    "chapter": context["chapter"],
                    "section": context["section"],
                    "subsection": context["subsection"],
                    "line": line_number,
                }
            else:
                try:
                    body, cursor = self._read_brace(text, cursor)
                except ValueError:
                    index = match.end()
                    continue
                yield {
                    "macro": command,
                    "title": "",
                    "body": body,
                    "chapter": context["chapter"],
                    "section": context["section"],
                    "subsection": context["subsection"],
                    "line": line_number,
                }
            index = cursor

    def _read_brace(self, text: str, index: int) -> tuple[str, int]:
        while index < len(text) and text[index].isspace():
            index += 1
        if index >= len(text) or text[index] != "{":
            return "", index
        depth = 0
        start = index + 1
        cursor = index
        while cursor < len(text):
            char = text[cursor]
            if char == "{":
                depth += 1
            elif char == "}":
                depth -= 1
                if depth == 0:
                    return text[start:cursor], cursor + 1
            cursor += 1
        raise ValueError("Unbalanced LaTeX braces encountered.")

    def _context_targets(self, subsection: str, section: str) -> list[str]:
        return CONTEXT_TO_KNOWLEDGE.get(subsection) or CONTEXT_TO_KNOWLEDGE.get(section, [])

    def _derive_example_title(self, entry: dict[str, Any], chapter_name: str, counter: int) -> str:
        excerpt = compact_excerpt(entry["body"], limit=42)
        label = entry["subsection"] or entry["section"] or chapter_name
        return f"{label}例题{counter:02d}：{excerpt}"

    def _split_targets(self, raw_value: str) -> list[str]:
        text = raw_value.replace("，", ",").replace("、", ",")
        return unique_keep_order(part.strip() for part in text.split(",") if part.strip())

    def _pick_question_chapter(self, target_ids: list[str]) -> str:
        counts = Counter(self.objects[target_id].chapter_id for target_id in target_ids)
        return counts.most_common(1)[0][0]

    def _question_level_label(self, level: str) -> str:
        return {"global": "全局层", "concept": "概念层", "method": "方法层", "demo": "演示"}.get(level, "问题")

    def _usage_hint(self, obj: KGObject) -> str:
        if obj.object_type == "KnowledgePoint":
            return "用于解释核心概念、衔接前置知识并支撑后续定理和题目。"
        if obj.object_type == "Theorem":
            return "用于给出关键结论，并在图谱中回连相关知识点。"
        if obj.object_type == "Example":
            return "用于展示定义验证、命题应用和典型推理结构。"
        if obj.object_type == "Question":
            return "用于检索演示、问题定位和证据链展示。"
        return ""

    def _write_jsonl(self, path: Path, rows: list[Any]) -> None:
        with path.open("w", encoding="utf-8") as handle:
            for row in rows:
                payload = row.to_dict() if hasattr(row, "to_dict") else asdict(row)
                handle.write(json.dumps(payload, ensure_ascii=False) + "\n")

    def _write_review(self, path: Path, rows: list[dict[str, Any]]) -> None:
        with path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)


def build_artifacts(settings: Settings, write_files: bool = True) -> dict[str, Any]:
    builder = DatasetBuilder(settings)
    return builder.write() if write_files else builder.build()


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def read_excel_records(path: Path, sheet_name: str) -> list[dict[str, str]]:
    with zipfile.ZipFile(path) as archive:
        shared_strings = _load_shared_strings(archive)
        workbook = ET.fromstring(archive.read("xl/workbook.xml"))
        rels = ET.fromstring(archive.read("xl/_rels/workbook.xml.rels"))
        rel_map = {rel.attrib["Id"]: rel.attrib["Target"] for rel in rels}
        target_path = None
        for sheet in workbook.find("a:sheets", EXCEL_NS):
            if sheet.attrib["name"] == sheet_name:
                rid = sheet.attrib["{http://schemas.openxmlformats.org/officeDocument/2006/relationships}id"]
                target_path = "xl/" + rel_map[rid]
                break
        if target_path is None:
            raise KeyError(f"Sheet {sheet_name} not found in {path.name}")
        root = ET.fromstring(archive.read(target_path))
        rows = []
        for row in root.iterfind(".//a:sheetData/a:row", EXCEL_NS):
            values = _parse_row(row, shared_strings)
            if values:
                rows.append(values)
    if not rows:
        return []
    header = rows[0]
    records = []
    for values in rows[1:]:
        record = {}
        for index, name in enumerate(header):
            if not name:
                continue
            record[name] = values[index] if index < len(values) else ""
        records.append(record)
    return records


def _load_shared_strings(archive: zipfile.ZipFile) -> list[str]:
    if "xl/sharedStrings.xml" not in archive.namelist():
        return []
    root = ET.fromstring(archive.read("xl/sharedStrings.xml"))
    values = []
    for item in root.findall("a:si", EXCEL_NS):
        texts = [text_node.text or "" for text_node in item.iterfind(".//a:t", EXCEL_NS)]
        values.append("".join(texts))
    return values


def _parse_row(row: ET.Element, shared_strings: list[str]) -> list[str]:
    values_by_column: dict[int, str] = {}
    for cell in row.findall("a:c", EXCEL_NS):
        ref = cell.attrib.get("r", "")
        column = _column_to_index(re.match(r"[A-Z]+", ref).group(0))
        cell_type = cell.attrib.get("t")
        value = ""
        if cell_type == "s":
            value_node = cell.find("a:v", EXCEL_NS)
            if value_node is not None:
                value = shared_strings[int(value_node.text)]
        elif cell_type == "inlineStr":
            value = "".join(node.text or "" for node in cell.iterfind(".//a:t", EXCEL_NS))
        else:
            value_node = cell.find("a:v", EXCEL_NS)
            if value_node is not None:
                value = value_node.text or ""
        values_by_column[column] = value.strip()
    if not values_by_column:
        return []
    max_column = max(values_by_column)
    return [values_by_column.get(index, "") for index in range(1, max_column + 1)]


def _column_to_index(column_ref: str) -> int:
    index = 0
    for char in column_ref:
        index = index * 26 + ord(char) - 64
    return index
