#!/usr/bin/env python3
"""Compatibility wrapper for paper-safe retrieval evaluation.

The previous version eagerly ran dense/reranker/graph-labeled modes. This
wrapper now defaults to the reproducible lexical baseline and requires explicit
flags for local-cache dense experiments.
"""

from __future__ import annotations

from run_all_evaluations import main


if __name__ == "__main__":
    main()
