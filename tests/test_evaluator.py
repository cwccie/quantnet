"""Tests for evaluation metrics."""
import pytest

from quantnet.evaluator import (
    compute_accuracy,
    compute_exact_match,
    compute_f1,
    compute_bleu,
    evaluate,
)


class TestAccuracy:
    def test_perfect(self):
        assert compute_accuracy(["a", "b", "c"], ["a", "b", "c"]) == 1.0

    def test_none_correct(self):
        assert compute_accuracy(["x", "y", "z"], ["a", "b", "c"]) == 0.0

    def test_partial(self):
        assert compute_accuracy(["a", "x", "c"], ["a", "b", "c"]) == pytest.approx(2 / 3)

    def test_case_insensitive(self):
        assert compute_accuracy(["A", "B"], ["a", "b"]) == 1.0

    def test_empty(self):
        assert compute_accuracy([], []) == 0.0


class TestExactMatch:
    def test_perfect(self):
        assert compute_exact_match(["hello world", "foo"], ["hello world", "foo"]) == 1.0

    def test_whitespace_normalized(self):
        assert compute_exact_match(["hello  world"], ["hello world"]) == 1.0

    def test_partial(self):
        assert compute_exact_match(["a", "b"], ["a", "c"]) == 0.5


class TestF1:
    def test_perfect(self):
        assert compute_f1(["the cat sat"], ["the cat sat"]) == 1.0

    def test_partial_overlap(self):
        score = compute_f1(["the cat sat on mat"], ["the cat lay on rug"])
        assert 0 < score < 1

    def test_no_overlap(self):
        assert compute_f1(["aaa bbb"], ["ccc ddd"]) == 0.0


class TestBleu:
    def test_perfect(self):
        score = compute_bleu(["the cat sat on the mat"], ["the cat sat on the mat"])
        assert score > 0.9

    def test_partial(self):
        score = compute_bleu(["the cat sat"], ["the cat sat on the mat"])
        assert 0 < score < 1

    def test_no_overlap(self):
        score = compute_bleu(["aaa bbb ccc"], ["xxx yyy zzz"])
        assert score == 0.0


class TestEvaluate:
    def test_dispatch(self):
        score = evaluate(["a", "b"], ["a", "b"], "accuracy")
        assert score == 1.0

    def test_unknown_metric(self):
        with pytest.raises(ValueError):
            evaluate([], [], "nonexistent")
