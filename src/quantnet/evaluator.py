"""Evaluation engine for benchmark results."""
from __future__ import annotations

import re
import logging
from dataclasses import dataclass, field
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)


@dataclass
class EvalResult:
    """Evaluation result for a single task."""
    task_name: str
    method_name: str
    metric_name: str
    score: float
    num_samples: int = 0
    per_sample_scores: list[float] = field(default_factory=list)
    latency_ms: float = 0.0
    tokens_per_second: float = 0.0
    metadata: dict[str, Any] = field(default_factory=dict)


def compute_accuracy(predictions: list[str], references: list[str]) -> float:
    if not predictions:
        return 0.0
    correct = sum(
        1 for p, r in zip(predictions, references) if p.strip().lower() == r.strip().lower()
    )
    return correct / len(predictions)


def compute_exact_match(predictions: list[str], references: list[str]) -> float:
    if not predictions:
        return 0.0
    scores = []
    for pred, ref in zip(predictions, references):
        pred_normalized = _normalize(pred)
        ref_normalized = _normalize(ref)
        scores.append(1.0 if pred_normalized == ref_normalized else 0.0)
    return float(np.mean(scores))


def compute_f1(predictions: list[str], references: list[str]) -> float:
    if not predictions:
        return 0.0
    f1_scores = []
    for pred, ref in zip(predictions, references):
        pred_tokens = set(pred.lower().split())
        ref_tokens = set(ref.lower().split())
        if not pred_tokens or not ref_tokens:
            f1_scores.append(0.0)
            continue
        common = pred_tokens & ref_tokens
        precision = len(common) / len(pred_tokens) if pred_tokens else 0
        recall = len(common) / len(ref_tokens) if ref_tokens else 0
        if precision + recall == 0:
            f1_scores.append(0.0)
        else:
            f1_scores.append(2 * precision * recall / (precision + recall))
    return float(np.mean(f1_scores))


def compute_bleu(predictions: list[str], references: list[str], max_n: int = 4) -> float:
    """Simplified BLEU score."""
    if not predictions:
        return 0.0
    scores = []
    for pred, ref in zip(predictions, references):
        pred_tokens = pred.lower().split()
        ref_tokens = ref.lower().split()
        if not pred_tokens or not ref_tokens:
            scores.append(0.0)
            continue
        ngram_scores = []
        for n in range(1, min(max_n + 1, len(pred_tokens) + 1)):
            pred_ngrams = [tuple(pred_tokens[i : i + n]) for i in range(len(pred_tokens) - n + 1)]
            ref_ngrams = [tuple(ref_tokens[i : i + n]) for i in range(len(ref_tokens) - n + 1)]
            if not pred_ngrams:
                ngram_scores.append(0.0)
                continue
            matches = sum(1 for pg in pred_ngrams if pg in ref_ngrams)
            ngram_scores.append(matches / len(pred_ngrams))
        brevity = min(1.0, len(pred_tokens) / max(len(ref_tokens), 1))
        if ngram_scores and all(s > 0 for s in ngram_scores):
            geo_mean = np.exp(np.mean(np.log(ngram_scores)))
            scores.append(float(brevity * geo_mean))
        else:
            scores.append(0.0)
    return float(np.mean(scores))


METRIC_FUNCTIONS = {
    "accuracy": compute_accuracy,
    "exact_match": compute_exact_match,
    "f1": compute_f1,
    "bleu": compute_bleu,
}


def evaluate(predictions: list[str], references: list[str], metric: str) -> float:
    func = METRIC_FUNCTIONS.get(metric)
    if func is None:
        raise ValueError(f"Unknown metric: {metric}. Available: {list(METRIC_FUNCTIONS.keys())}")
    return func(predictions, references)


def _normalize(text: str) -> str:
    text = text.strip().lower()
    text = re.sub(r"\s+", " ", text)
    return text
