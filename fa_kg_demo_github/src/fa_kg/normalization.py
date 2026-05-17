from __future__ import annotations

import re
from typing import Iterable


ALIAS_MAP: dict[str, list[str]] = {
    "压缩映像原理": ["压缩映射原理", "Banach不动点定理", "Banach 不动点定理"],
    "Bairé纲定理": ["Baire纲定理", "Baire 纲定理"],
    "Arzelà-Ascoli定理": ["Arzela-Ascoli定理", "阿尔泽拉-阿斯科利定理"],
    "赋范空间的基本概念": ["赋范线性空间基本概念", "线性赋范空间基本概念"],
    "赋范空间的例子": ["赋范线性空间的例子"],
    "内积空间基本概念": ["内积空间的基本概念", "Hilbert空间基础"],
    "Hilbert空间中的投影定理": ["投影定理", "最佳逼近定理"],
    "Riesz引理": ["黎斯引理"],
}


def unique_keep_order(items: Iterable[str]) -> list[str]:
    seen: set[str] = set()
    ordered: list[str] = []
    for item in items:
        normalized = item.strip()
        if not normalized or normalized in seen:
            continue
        seen.add(normalized)
        ordered.append(normalized)
    return ordered


def alias_candidates(title: str) -> list[str]:
    aliases = [title]
    aliases.extend(ALIAS_MAP.get(title, []))
    return unique_keep_order(aliases)


def clean_whitespace(text: str) -> str:
    text = text.replace("\u3000", " ")
    return re.sub(r"\s+", " ", text).strip()


def strip_latex(text: str) -> str:
    text = text.replace("\\quad", " ")
    text = text.replace("\\qquad", " ")
    text = text.replace("\\,", " ")
    text = re.sub(r"\\textcolor\{[^}]+\}\{([^}]*)\}", r"\1", text)
    text = re.sub(r"\\[a-zA-Z]+\*?(?:\[[^\]]*\])?", " ", text)
    text = text.replace("{", " ").replace("}", " ")
    text = text.replace("$", " ")
    text = text.replace("&", " ")
    text = text.replace("_", " ")
    text = text.replace("^", " ")
    text = text.replace("~", " ")
    text = re.sub(r"[_^]", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def compact_excerpt(text: str, limit: int = 160) -> str:
    normalized = clean_whitespace(strip_latex(text))
    if len(normalized) <= limit:
        return normalized
    return normalized[: limit - 1].rstrip() + "…"


def build_keywords(
    title: str,
    chapter_name: str,
    aliases: list[str],
    seeds: Iterable[str],
) -> list[str]:
    items = [title, chapter_name]
    items.extend(aliases)
    items.extend(seeds)
    return unique_keep_order(item for item in items if item)


def build_content_normalized(
    *,
    title: str,
    aliases: list[str],
    chapter_name: str,
    object_type: str,
    prerequisites: list[str],
    core_text: str,
    keywords: list[str],
    usage: str = "",
) -> str:
    parts = [
        f"名称：{title}",
        f"别名：{'、'.join(alias for alias in aliases if alias != title) or '无'}",
        f"所属章节：{chapter_name}",
        f"类型：{object_type}",
        f"前置知识：{'、'.join(prerequisites) or '无'}",
        f"核心表述：{compact_excerpt(core_text, limit=220) or '待补充'}",
        f"关键词：{'、'.join(keywords) or '无'}",
    ]
    if usage:
        parts.append(f"常见问法/用途：{usage}")
    return " | ".join(parts)

