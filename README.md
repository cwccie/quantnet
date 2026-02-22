# quantnet

**Network-specific model quantization benchmarks for infrastructure NLP tasks.**

[![CI](https://github.com/cwccie/quantnet/actions/workflows/ci.yml/badge.svg)](https://github.com/cwccie/quantnet/actions/workflows/ci.yml)
[![Python 3.9+](https://img.shields.io/badge/python-3.9+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

## Problem

Model quantization benchmarks focus on general NLP tasks (MMLU, HellaSwag). But infrastructure teams need to know: does GPTQ-4bit still parse Cisco configs accurately? Does AWQ break CVE extraction? Can a Q4_K_M GGUF model troubleshoot BGP issues?

## Solution

quantnet provides a benchmarking framework with infrastructure-specific NLP tasks, standardized evaluation metrics, and hardware-aware memory estimation. Plug in your quantized model's predictions and get comparable results.

## Architecture

```
┌──────────────┐     ┌──────────────┐     ┌──────────────┐
│  Methods     │     │   Tasks      │     │  Hardware    │
│  Registry    │     │  (5 infra    │     │  Profiles    │
│  (9 quant    │     │   NLP tasks) │     │  (5 GPUs)   │
│   methods)   │     │              │     │              │
└──────┬───────┘     └──────┬───────┘     └──────┬───────┘
       │                    │                     │
       └────────────┬───────┘                     │
                    │                             │
             ┌──────▼───────┐              ┌──────▼───────┐
             │  Benchmark   │              │   Memory     │
             │  Runner      │              │   Estimator  │
             └──────┬───────┘              └──────────────┘
                    │
             ┌──────▼───────┐
             │  Evaluator   │
             │  (accuracy,  │
             │   F1, BLEU,  │
             │   exact)     │
             └──────┬───────┘
                    │
             ┌──────▼───────┐
             │   Results    │
             │   Analysis   │
             └──────────────┘
```

## Features

- **9 quantization methods**: FP32, FP16, INT8, GPTQ-4/8, AWQ-4, GGUF Q4_K_M/Q5_K_M/Q8_0
- **5 infrastructure NLP tasks**: config parsing, log classification, CVE extraction, troubleshooting QA, command generation
- **4 evaluation metrics**: accuracy, F1, exact match, BLEU
- **5 hardware profiles**: A100, RTX 4090, T4, MI50, CPU-only
- **Memory estimation**: predict if a model fits on your hardware
- **Pareto analysis**: find optimal quality-vs-size tradeoffs

## Install

```bash
pip install quantnet
```

## Quick Start

```bash
# List available methods and tasks
quantnet list-methods
quantnet list-tasks

# Estimate memory for 7B model across all methods
quantnet estimate-memory --model-size 7

# Check if 7B GPTQ-4bit fits on T4
quantnet estimate-memory --model-size 7 --method gptq-4bit --profile t4-16gb

# Run simulated benchmark
quantnet benchmark --model-size 7

# Compare two methods
quantnet compare fp32 gptq-4bit
```

## API

```python
from quantnet.benchmark import BenchmarkRunner, BenchmarkConfig
from quantnet.profiles import estimate_fit

# Run benchmark with your model's predictions
runner = BenchmarkRunner()
result = runner.run_with_predictions(
    task_name="log_classification",
    method_name="gptq-4bit",
    predictions=["interface_down", "security_deny", "interface_up", ...]
)
print(f"Score: {result.score:.4f}")

# Check hardware fit
fit = estimate_fit(model_params_b=7.0, method_name="gptq-4bit", profile_name="t4-16gb")
print(f"Fits: {fit['fits']}, Memory: {fit['estimated_memory_gb']:.2f} GB")
```

## License

MIT
