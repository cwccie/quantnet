"""Benchmark runner."""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any

from quantnet.methods import METHODS, get_method
from quantnet.tasks import TASKS, get_task
from quantnet.evaluator import evaluate

logger = logging.getLogger(__name__)


@dataclass
class BenchmarkConfig:
    """Configuration for a benchmark run."""
    methods: list[str] = field(default_factory=lambda: list(METHODS.keys()))
    tasks: list[str] = field(default_factory=lambda: list(TASKS.keys()))
    model_params_b: float = 7.0  # billion parameters
    num_runs: int = 1


@dataclass
class BenchmarkResult:
    """Result from a benchmark run."""
    task_name: str
    method_name: str
    metric_name: str
    score: float
    memory_gb: float = 0.0
    compression_ratio: float = 1.0
    num_samples: int = 0


class BenchmarkRunner:
    """Runs benchmark evaluations."""

    def __init__(self, config: BenchmarkConfig | None = None):
        self.config = config or BenchmarkConfig()
        self.results: list[BenchmarkResult] = []

    def run_with_predictions(
        self, task_name: str, method_name: str, predictions: list[str]
    ) -> BenchmarkResult:
        """Evaluate predictions against a task."""
        task = get_task(task_name)
        method = get_method(method_name)
        if not task:
            raise ValueError(f"Unknown task: {task_name}")
        if not method:
            raise ValueError(f"Unknown method: {method_name}")

        references = [s.expected for s in task.samples[: len(predictions)]]
        score = evaluate(predictions, references, task.metric)

        result = BenchmarkResult(
            task_name=task_name,
            method_name=method_name,
            metric_name=task.metric,
            score=score,
            memory_gb=method.memory_estimate_gb(self.config.model_params_b),
            compression_ratio=method.compression_ratio(),
            num_samples=len(predictions),
        )
        self.results.append(result)
        return result

    def run_simulated(
        self, baseline_scores: dict[str, float] | None = None
    ) -> list[BenchmarkResult]:
        """Run simulated benchmark with degradation estimates.

        For demonstration/testing -- simulates score degradation based on bit width.
        """
        if baseline_scores is None:
            baseline_scores = {t: 0.85 for t in self.config.tasks}

        results = []
        for task_name in self.config.tasks:
            task = get_task(task_name)
            if not task:
                continue
            baseline = baseline_scores.get(task_name, 0.85)
            for method_name in self.config.methods:
                method = get_method(method_name)
                if not method:
                    continue
                # Simulate degradation: less bits = more degradation
                degradation = max(0, (32 - method.bits) * 0.005)
                score = max(0, baseline - degradation)
                result = BenchmarkResult(
                    task_name=task_name,
                    method_name=method_name,
                    metric_name=task.metric,
                    score=round(score, 4),
                    memory_gb=method.memory_estimate_gb(self.config.model_params_b),
                    compression_ratio=method.compression_ratio(),
                    num_samples=len(task.samples),
                )
                results.append(result)
        self.results.extend(results)
        return results

    def get_results_table(self) -> list[dict[str, Any]]:
        """Get results as list of dicts for tabular display."""
        return [
            {
                "task": r.task_name,
                "method": r.method_name,
                "metric": r.metric_name,
                "score": r.score,
                "memory_gb": r.memory_gb,
                "compression": r.compression_ratio,
            }
            for r in self.results
        ]

    def compare_methods(self, method_a: str, method_b: str) -> list[dict]:
        """Compare two methods across tasks."""
        comparisons = []
        for task_name in set(r.task_name for r in self.results):
            a_results = [
                r
                for r in self.results
                if r.method_name == method_a and r.task_name == task_name
            ]
            b_results = [
                r
                for r in self.results
                if r.method_name == method_b and r.task_name == task_name
            ]
            if a_results and b_results:
                comparisons.append(
                    {
                        "task": task_name,
                        method_a: a_results[0].score,
                        method_b: b_results[0].score,
                        "diff": a_results[0].score - b_results[0].score,
                        "memory_savings_gb": a_results[0].memory_gb - b_results[0].memory_gb,
                    }
                )
        return comparisons
