"""Result storage and analysis utilities."""
from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path

from quantnet.benchmark import BenchmarkResult


def save_results(results: list[BenchmarkResult], path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    data = [asdict(r) for r in results]
    with open(path, "w") as f:
        json.dump(data, f, indent=2)


def load_results(path: str | Path) -> list[BenchmarkResult]:
    path = Path(path)
    with open(path) as f:
        data = json.load(f)
    return [BenchmarkResult(**r) for r in data]


def format_table(results: list[BenchmarkResult], sort_by: str = "score") -> str:
    if not results:
        return "No results"
    lines = []
    header = (
        f"{'Task':25s} {'Method':15s} {'Metric':12s} "
        f"{'Score':8s} {'Memory GB':10s} {'Compress':8s}"
    )
    lines.append(header)
    lines.append("-" * len(header))

    sorted_results = sorted(results, key=lambda r: getattr(r, sort_by, 0), reverse=True)
    for r in sorted_results:
        lines.append(
            f"{r.task_name:25s} {r.method_name:15s} {r.metric_name:12s} "
            f"{r.score:8.4f} {r.memory_gb:10.2f} {r.compression_ratio:8.1f}x"
        )
    return "\n".join(lines)


def best_method_per_task(results: list[BenchmarkResult]) -> dict[str, BenchmarkResult]:
    best: dict[str, BenchmarkResult] = {}
    for r in results:
        if r.task_name not in best or r.score > best[r.task_name].score:
            best[r.task_name] = r
    return best


def pareto_frontier(results: list[BenchmarkResult]) -> list[BenchmarkResult]:
    """Find Pareto-optimal methods (best score for each memory level)."""
    sorted_by_memory = sorted(results, key=lambda r: r.memory_gb)
    frontier = []
    best_score = -1.0
    for r in sorted_by_memory:
        if r.score > best_score:
            frontier.append(r)
            best_score = r.score
    return frontier
