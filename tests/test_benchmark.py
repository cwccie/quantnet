"""Tests for benchmark runner."""
from quantnet.benchmark import BenchmarkRunner, BenchmarkConfig


class TestBenchmarkRunner:
    def test_simulated(self, runner):
        results = runner.run_simulated()
        assert len(results) > 0
        assert all(0 <= r.score <= 1 for r in results)

    def test_with_predictions(self, runner):
        predictions = ["interface_down", "security_deny", "interface_up"]
        result = runner.run_with_predictions("log_classification", "fp32", predictions)
        assert result.score >= 0
        assert result.method_name == "fp32"

    def test_compare_methods(self, runner):
        runner.run_simulated()
        comparisons = runner.compare_methods("fp32", "gptq-4bit")
        assert len(comparisons) > 0
        for c in comparisons:
            assert "diff" in c

    def test_results_table(self, runner):
        runner.run_simulated()
        table = runner.get_results_table()
        assert len(table) > 0
        assert all("score" in r for r in table)

    def test_fp32_higher_than_4bit(self, runner):
        results = runner.run_simulated()
        fp32_scores = {r.task_name: r.score for r in results if r.method_name == "fp32"}
        gptq4_scores = {r.task_name: r.score for r in results if r.method_name == "gptq-4bit"}
        for task in fp32_scores:
            if task in gptq4_scores:
                assert fp32_scores[task] >= gptq4_scores[task]

    def test_custom_config(self):
        config = BenchmarkConfig(methods=["fp32", "fp16"], tasks=["config_parsing"])
        runner = BenchmarkRunner(config)
        results = runner.run_simulated()
        assert all(r.method_name in ("fp32", "fp16") for r in results)
        assert all(r.task_name == "config_parsing" for r in results)
