#!/usr/bin/env python3
"""Run paper-safe evaluation modes and save structured results."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[1]
WORKSPACE_ROOT = PROJECT_ROOT.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

from evaluate_synthetic_queries import evaluate  # noqa: E402


def metric(result: dict[str, Any], key: str) -> float:
    return float(result.get(key, (result.get("metrics_overall") or {}).get(key, 0.0)) or 0.0)


def selected_modes(include_dense: bool, include_graph_context: bool) -> list[str]:
    modes = ["lexical"]
    if include_dense:
        modes.extend(["dense", "dense-rerank"])
    if include_graph_context:
        modes.append("dense-rerank-graph")
    return modes


def print_summary(results: list[dict[str, Any]]) -> None:
    print("\n" + "=" * 110)
    print("PAPER-SAFE EVALUATION SUMMARY")
    print("=" * 110)
    header = (
        "mode".ljust(22)
        + " | status".ljust(24)
        + " | Hit@1"
        + " | Hit@5"
        + " | Recall@5"
        + " | MRR"
        + " | MAP@5"
        + " | GraphOnly@5"
    )
    print(header)
    print("-" * len(header))
    for result in results:
        status = (result.get("backend_summary") or {}).get("paper_result_status", "unknown")
        row = (
            result["mode"].ljust(22)
            + f" | {status}".ljust(24)
            + f" | {metric(result, 'Hit@1'):.4f}"
            + f" | {metric(result, 'Hit@5'):.4f}"
            + f" | {metric(result, 'Recall@5'):.4f}"
            + f" | {metric(result, 'MRR'):.4f}"
            + f" | {metric(result, 'MAP@5'):.4f}"
            + f" | {metric(result, 'GraphOnlyRecovery@5'):.4f}"
        )
        print(row)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Run structured retrieval evaluations. By default only lexical is run; "
            "dense/reranker modes use local cache only and must pass backend audit."
        )
    )
    parser.add_argument(
        "--query-file",
        type=Path,
        default=WORKSPACE_ROOT / "论文材料" / "retrieval_eval_queries_synthetic.json",
    )
    parser.add_argument("--include-dense", action="store_true", help="Also run dense and dense-rerank.")
    parser.add_argument(
        "--include-graph-context",
        action="store_true",
        help="Also run the dense-rerank-graph compatibility/context mode.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=WORKSPACE_ROOT / "论文材料" / "evaluation_results.json",
    )
    args = parser.parse_args()

    modes = selected_modes(args.include_dense, args.include_graph_context)
    print(f"Modes to evaluate: {', '.join(modes)}")
    print("Dense/reranker modes are local-cache-only and are marked incomplete if fallback occurs.")

    results = [evaluate(args.query_file, mode) for mode in modes]
    print_summary(results)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nResults saved to: {args.output}")


if __name__ == "__main__":
    main()
