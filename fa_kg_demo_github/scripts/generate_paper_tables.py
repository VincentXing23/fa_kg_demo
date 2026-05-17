#!/usr/bin/env python3
"""Generate paper-ready evaluation result tables."""

import json
from pathlib import Path
from typing import Any

WORKSPACE_ROOT = Path(__file__).resolve().parents[2]


def load_evaluation_results() -> list[dict[str, Any]]:
    """Load evaluation results from JSON file."""
    result_file = WORKSPACE_ROOT / "论文材料" / "evaluation_results.json"
    if result_file.exists():
        with open(result_file, "r", encoding="utf-8") as f:
            payload = json.load(f)
            if isinstance(payload, dict):
                return [payload]
            return payload
    return []


def metric(result: dict[str, Any], key: str, default: float = 0.0) -> float:
    if key in result:
        return float(result.get(key) or default)
    return float((result.get("metrics_overall") or {}).get(key, default) or default)


def mode_name(result: dict[str, Any]) -> str:
    mode = result.get("mode")
    return {
        "lexical": "轻量级离线基线",
        "dense": "BGE-M3 语义召回",
        "dense-rerank": "BGE-M3 + Reranker",
        "dense-rerank-graph": "图谱上下文展示",
    }.get(mode, str(mode))


def status_label(result: dict[str, Any]) -> str:
    status = ((result.get("backend_summary") or {}).get("paper_result_status") or "").strip()
    if status == "fallback_or_incomplete":
        return "仅作设计组"
    if result.get("mode") == "dense-rerank-graph":
        return "上下文评估"
    return "可用于结果表"


def generate_retrieval_table(results: list[dict[str, Any]]) -> str:
    """Generate retrieval performance table (for paper Table 4-1)."""
    if not results:
        return "No results available"
    
    lines = []
    lines.append("\\begin{table}[!htbp]")
    lines.append("    \\centering")
    lines.append("    \\caption{课程知识对象排序检索性能（40条模拟学习者查询）}")
    lines.append("    \\label{tab:retrieval-performance}")
    lines.append("    \\begin{tabular}{llcccccc}")
    lines.append("        \\toprule")
    lines.append("        方法 & 状态 & Hit@1 & Hit@5 & Recall@5 & MRR & MAP@5 & nDCG@5 \\\\")
    lines.append("        \\midrule")
    
    for result in results:
        if "error" in result:
            continue
        
        hit1 = f"{metric(result, 'Hit@1')*100:.1f}\\%"
        hit5 = f"{metric(result, 'Hit@5')*100:.1f}\\%"
        recall5 = f"{metric(result, 'Recall@5')*100:.1f}\\%"
        mrr = f"{metric(result, 'MRR'):.4f}"
        map5 = f"{metric(result, 'MAP@5'):.4f}"
        ndcg5 = f"{metric(result, 'nDCG@5'):.4f}"
        
        lines.append(
            f"        {mode_name(result)} & {status_label(result)} & {hit1} & {hit5} & "
            f"{recall5} & {mrr} & {map5} & {ndcg5} \\\\"
        )
    
    lines.append("        \\bottomrule")
    lines.append("    \\end{tabular}")
    lines.append("    \\caption*{注：若语义模型发生离线回退，该实验组仅作为设计组保留，不进入强结论比较。}")
    lines.append("\\end{table}")
    
    return "\n".join(lines)


def generate_graph_context_table(results: list[dict[str, Any]]) -> str:
    """Generate graph-context coverage table."""
    if not results:
        return "No results available"

    lines = []
    lines.append("\\begin{table}[!htbp]")
    lines.append("    \\centering")
    lines.append("    \\caption{图谱上下文补充效果（40条模拟学习者查询）}")
    lines.append("    \\label{tab:graph-context-coverage}")
    lines.append("    \\begin{tabular}{lcccc}")
    lines.append("        \\toprule")
    lines.append("        方法 & ContextHit@5 & GraphOnlyRecovery@5 & GraphSupplementHit@5 & ChapterFilterCompliance@5 \\\\")
    lines.append("        \\midrule")
    for result in results:
        if "error" in result:
            continue
        context = f"{metric(result, 'ContextHit@5')*100:.1f}\\%"
        recovery = f"{metric(result, 'GraphOnlyRecovery@5')*100:.1f}\\%"
        supplement = f"{metric(result, 'GraphSupplementHit@5')*100:.1f}\\%"
        chapter = f"{metric(result, 'ChapterFilterCompliance@5', metric(result, 'ChapterAccuracy@5'))*100:.1f}\\%"
        lines.append(f"        {mode_name(result)} & {context} & {recovery} & {supplement} & {chapter} \\\\")
    lines.append("        \\bottomrule")
    lines.append("    \\end{tabular}")
    lines.append("    \\caption*{注：图谱上下文用于补充相关对象和证据路径，不等同于改变 top objects 排序。}")
    lines.append("\\end{table}")
    return "\n".join(lines)


def generate_markdown_table(results: list[dict[str, Any]]) -> str:
    """Generate markdown version of results table."""
    if not results:
        return "No results available"
    
    lines = []
    lines.append("## 评估结果汇总\n")
    lines.append("| 方法 | 状态 | Hit@1 | Hit@5 | Recall@5 | MRR | MAP@5 | nDCG@5 | ContextHit@5 | GraphOnlyRecovery@5 |")
    lines.append("|------|------|-------|-------|----------|-----|-------|--------|--------------|---------------------|")
    
    for result in results:
        if "error" in result:
            lines.append(f"| {result['mode']} | ERROR: {result['error']} ||||||||")
            continue
        
        hit1 = f"{metric(result, 'Hit@1'):.4f}"
        hit5 = f"{metric(result, 'Hit@5'):.4f}"
        recall5 = f"{metric(result, 'Recall@5'):.4f}"
        mrr = f"{metric(result, 'MRR'):.4f}"
        map5 = f"{metric(result, 'MAP@5'):.4f}"
        ndcg5 = f"{metric(result, 'nDCG@5'):.4f}"
        context = f"{metric(result, 'ContextHit@5'):.4f}"
        recovery = f"{metric(result, 'GraphOnlyRecovery@5'):.4f}"
        
        lines.append(
            f"| {mode_name(result)} | {status_label(result)} | {hit1} | {hit5} | {recall5} | "
            f"{mrr} | {map5} | {ndcg5} | {context} | {recovery} |"
        )
    
    return "\n".join(lines)


def generate_analysis_text(results: list[dict[str, Any]]) -> str:
    """Generate text analysis of results."""
    if not results:
        return "Insufficient results for analysis"
    
    lines = []
    lines.append("## 实验结果分析\n")
    lines.append("本组实验用于验证原型系统在课程知识定位与关系化解释方面的可行性。结果解释以实际 backend 审计为准；若语义模型或 reranker 在离线环境中回退到轻量级词汇检索，则该实验组只作为后续扩展设计保留。")
    lines.append("")
    
    # Get results by mode
    results_by_mode = {r.get("mode"): r for r in results if "error" not in r}
    
    if "lexical" in results_by_mode:
        lex = results_by_mode["lexical"]
        lines.append("### 轻量级离线基线")
        lines.append(f"- Hit@1: {metric(lex, 'Hit@1')*100:.1f}%")
        lines.append(f"- Hit@5: {metric(lex, 'Hit@5')*100:.1f}%")
        lines.append(f"- Recall@5: {metric(lex, 'Recall@5')*100:.1f}%")
        lines.append(f"- MRR: {metric(lex, 'MRR'):.4f}")
        lines.append("该结果说明，即使在不依赖外部模型的条件下，课程对象的标题、别名与标准化文本也已经能够支撑小规模原型验证。由于查询来自课程材料改写，该结果不宜外推为真实开放场景效果。")
        lines.append("")
    
    if "dense" in results_by_mode:
        dense = results_by_mode["dense"]
        lex = results_by_mode.get("lexical", {})
        lines.append("### BGE-M3 语义召回实验组")
        lines.append(f"- Hit@1: {metric(dense, 'Hit@1')*100:.1f}%")
        lines.append(f"- Hit@5: {metric(dense, 'Hit@5')*100:.1f}%")
        lines.append(f"- MRR: {metric(dense, 'MRR'):.4f}")
        if lex:
            delta_hit5 = (metric(dense, "Hit@5") - metric(lex, "Hit@5")) * 100
            lines.append(f"- 相对轻量级基线的 Hit@5 变化: {delta_hit5:+.1f}%")
        if status_label(dense) != "可用于结果表":
            lines.append("- backend 审计显示该组存在回退或不完整情况，论文中应将其作为实验设计而不是正式对比结论。")
        lines.append("")
    
    if "dense-rerank" in results_by_mode:
        rerank = results_by_mode["dense-rerank"]
        dense = results_by_mode.get("dense", {})
        lines.append("### 语义召回 + 重排实验组")
        lines.append(f"- Hit@1: {metric(rerank, 'Hit@1')*100:.1f}%")
        lines.append(f"- Hit@5: {metric(rerank, 'Hit@5')*100:.1f}%")
        lines.append(f"- MRR: {metric(rerank, 'MRR'):.4f}")
        if dense:
            delta = (metric(rerank, "Hit@5") - metric(dense, "Hit@5")) * 100
            lines.append(f"- 相对语义召回的 Hit@5 变化: {delta:+.1f}%")
        if status_label(rerank) != "可用于结果表":
            lines.append("- 若 reranker 未实际加载，该组只说明系统预留了重排链路，不能用于证明重排收益。")
        lines.append("")
    
    if "dense-rerank-graph" in results_by_mode:
        graph = results_by_mode["dense-rerank-graph"]
        lines.append("### 图谱上下文增强展示")
        lines.append(f"- ContextHit@5: {metric(graph, 'ContextHit@5')*100:.1f}%")
        lines.append(f"- GraphOnlyRecovery@5: {metric(graph, 'GraphOnlyRecovery@5')*100:.1f}%")
        lines.append(f"- GraphSupplementHit@5: {metric(graph, 'GraphSupplementHit@5')*100:.1f}%")
        lines.append("该组体现了系统在排序结果之外组织相关知识点、定理、例题和证据路径的能力，可作为课程知识解释与学习路径推荐的支撑。")
        lines.append("")
    
    return "\n".join(lines)


def main():
    results = load_evaluation_results()
    
    if results:
        # Generate LaTeX table
        latex_table = generate_retrieval_table(results)
        print(latex_table)
        print("\n" + "="*80 + "\n")
        graph_table = generate_graph_context_table(results)
        print(graph_table)
        print("\n" + "="*80 + "\n")
        
        # Generate Markdown table
        md_table = generate_markdown_table(results)
        print(md_table)
        print("\n" + "="*80 + "\n")
        
        # Generate analysis
        analysis = generate_analysis_text(results)
        print(analysis)
        
        # Save to file
        output_file = WORKSPACE_ROOT / "论文材料" / "evaluation_analysis.md"
        with open(output_file, "w", encoding="utf-8") as f:
            f.write("# 实验评估结果\n\n")
            f.write(latex_table)
            f.write("\n\n")
            f.write(graph_table)
            f.write("\n\n")
            f.write(md_table)
            f.write("\n\n")
            f.write(analysis)
        
        print(f"\n\nAnalysis saved to: {output_file}")
    else:
        print("No evaluation results found. Please run evaluations first.")


if __name__ == "__main__":
    main()
