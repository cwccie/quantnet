"""Test fixtures for quantnet."""
import pytest
from quantnet.methods import get_method
from quantnet.tasks import get_task
from quantnet.benchmark import BenchmarkRunner, BenchmarkConfig


@pytest.fixture
def fp32_method():
    return get_method("fp32")


@pytest.fixture
def gptq4_method():
    return get_method("gptq-4bit")


@pytest.fixture
def config_task():
    return get_task("config_parsing")


@pytest.fixture
def log_task():
    return get_task("log_classification")


@pytest.fixture
def runner():
    return BenchmarkRunner(BenchmarkConfig(model_params_b=7.0))
