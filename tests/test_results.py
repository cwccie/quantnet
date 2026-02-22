"""Tests for result utilities."""
import tempfile
from pathlib import Path

from quantnet.benchmark import BenchmarkResult
from quantnet.results import (
    save_results,
    load_results,
    format_table,
    best_method_per_task,
    pareto_frontier,
)


class TestResults:
    def test_save_load(self):
        results = [
            BenchmarkResult(
                task_name="t1", method_name="fp32",
                metric_name="accuracy", score=0.9, memory_gb=33.6,
            ),
            BenchmarkResult(
                task_name="t1", method_name="gptq-4bit",
                metric_name="accuracy", score=0.85, memory_gb=4.2,
            ),
        ]
        with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as f:
            path = f.name
        save_results(results, path)
        loaded = load_results(path)
        assert len(loaded) == 2
        assert loaded[0].score == 0.9
        Path(path).unlink()

    def test_format_table(self):
        results = [
            BenchmarkResult(
                task_name="t1", method_name="fp32",
                metric_name="acc", score=0.9, memory_gb=33.6, compression_ratio=1.0,
            )
        ]
        table = format_table(results)
        assert "fp32" in table
        assert "0.9" in table

    def test_best_method(self):
        results = [
            BenchmarkResult(task_name="t1", method_name="fp32", metric_name="acc", score=0.9),
            BenchmarkResult(task_name="t1", method_name="gptq", metric_name="acc", score=0.85),
        ]
        best = best_method_per_task(results)
        assert best["t1"].method_name == "fp32"

    def test_pareto_frontier(self):
        results = [
            BenchmarkResult(
                task_name="t1", method_name="fp32",
                metric_name="acc", score=0.9, memory_gb=33.6,
            ),
            BenchmarkResult(
                task_name="t1", method_name="gptq",
                metric_name="acc", score=0.85, memory_gb=4.2,
            ),
            BenchmarkResult(
                task_name="t1", method_name="int8",
                metric_name="acc", score=0.88, memory_gb=8.4,
            ),
        ]
        frontier = pareto_frontier(results)
        assert len(frontier) >= 1
