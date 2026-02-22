"""CLI interface for quantnet."""
from __future__ import annotations

import logging

import click

from quantnet.methods import list_methods, get_method, METHODS
from quantnet.tasks import list_tasks
from quantnet.profiles import list_profiles, estimate_fit
from quantnet.benchmark import BenchmarkRunner, BenchmarkConfig
from quantnet.results import format_table, save_results


@click.group()
@click.option("--verbose", "-v", is_flag=True)
def cli(verbose: bool) -> None:
    """quantnet -- Network model quantization benchmarks."""
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(level=level, format="%(name)s %(levelname)s: %(message)s")


@cli.command("list-methods")
@click.option("--format", "-f", "fmt", default=None, help="Filter by format (gptq, awq, gguf)")
@click.option("--max-bits", type=int, default=None, help="Maximum bits")
def methods_cmd(fmt: str | None, max_bits: int | None) -> None:
    """List quantization methods."""
    for m in list_methods(fmt, max_bits):
        click.echo(f"  {m.name:15s} {m.format:8s} {m.bits:2d}-bit  {m.description}")


@cli.command("list-tasks")
@click.option("--category", "-c", default=None, help="Filter by category")
def tasks_cmd(category: str | None) -> None:
    """List benchmark tasks."""
    for t in list_tasks(category):
        click.echo(
            f"  {t.name:25s} [{t.category:15s}] "
            f"{t.metric:12s} ({len(t)} samples) {t.description}"
        )


@cli.command("list-profiles")
def profiles_cmd() -> None:
    """List hardware profiles."""
    for p in list_profiles():
        click.echo(f"  {p.name:20s} {p.memory_gb:6.0f} GB  {p.compute_type:3s}  {p.description}")


@cli.command("estimate-memory")
@click.option("--model-size", "-m", default=7.0, help="Model size in billions of parameters")
@click.option("--method", "-M", default=None, help="Specific method (default: all)")
@click.option("--profile", "-p", default=None, help="Hardware profile for fit check")
def estimate_memory(model_size: float, method: str | None, profile: str | None) -> None:
    """Estimate memory requirements for quantized models."""
    methods_to_check = [method] if method else list(METHODS.keys())
    for method_name in methods_to_check:
        m = get_method(method_name)
        if not m:
            continue
        mem = m.memory_estimate_gb(model_size)
        ratio = m.compression_ratio()
        line = f"  {m.name:15s} {m.bits:2d}-bit  {mem:6.2f} GB  {ratio:.1f}x compression"
        if profile:
            fit = estimate_fit(model_size, method_name, profile)
            fits_str = "FITS" if fit.get("fits") else "TOO LARGE"
            line += f"  [{fits_str}]"
        click.echo(line)


@cli.command()
@click.option("--model-size", "-m", default=7.0, help="Model size (B params)")
@click.option("--output", "-o", default=None, help="Save results to JSON")
def benchmark(model_size: float, output: str | None) -> None:
    """Run simulated benchmark across all tasks and methods."""
    config = BenchmarkConfig(model_params_b=model_size)
    runner = BenchmarkRunner(config)
    results = runner.run_simulated()

    click.echo(format_table(results))

    if output:
        save_results(results, output)
        click.echo(f"\nSaved {len(results)} results to {output}")


@cli.command()
@click.argument("method_a")
@click.argument("method_b")
@click.option("--model-size", "-m", default=7.0)
def compare(method_a: str, method_b: str, model_size: float) -> None:
    """Compare two quantization methods."""
    config = BenchmarkConfig(model_params_b=model_size, methods=[method_a, method_b])
    runner = BenchmarkRunner(config)
    runner.run_simulated()

    comparisons = runner.compare_methods(method_a, method_b)
    for c in comparisons:
        diff = c["diff"]
        sign = "+" if diff >= 0 else ""
        click.echo(
            f"  {c['task']:25s} {method_a}: {c[method_a]:.4f}  "
            f"{method_b}: {c[method_b]:.4f}  diff: {sign}{diff:.4f}"
        )
