"""Quantization method definitions and registry."""
from __future__ import annotations
from dataclasses import dataclass, field
from typing import Any


@dataclass
class QuantMethod:
    """A quantization method specification."""
    name: str
    format: str  # pytorch, gptq, awq, gguf, onnx
    bits: int  # effective bits per weight
    description: str = ""
    group_size: int = 0  # for GPTQ/AWQ
    symmetric: bool = False
    tags: list[str] = field(default_factory=list)

    def memory_estimate_gb(self, param_count_b: float) -> float:
        """Estimate memory in GB for a model with param_count_b billion parameters."""
        bytes_per_param = self.bits / 8
        base_gb = param_count_b * bytes_per_param
        overhead = 1.2  # 20% overhead for activations, KV cache, etc.
        return base_gb * overhead

    def compression_ratio(self, baseline_bits: int = 32) -> float:
        return baseline_bits / self.bits if self.bits > 0 else 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name, "format": self.format, "bits": self.bits,
            "description": self.description, "group_size": self.group_size,
        }


# Pre-built method registry
METHODS: dict[str, QuantMethod] = {
    "fp32": QuantMethod(
        name="fp32", format="pytorch", bits=32,
        description="Full precision (baseline)",
        tags=["baseline", "pytorch"],
    ),
    "fp16": QuantMethod(
        name="fp16", format="pytorch", bits=16,
        description="Half precision",
        tags=["pytorch", "gpu"],
    ),
    "int8": QuantMethod(
        name="int8", format="pytorch", bits=8,
        description="8-bit integer quantization (LLM.int8())",
        tags=["pytorch", "bitsandbytes"],
    ),
    "gptq-4bit": QuantMethod(
        name="gptq-4bit", format="gptq", bits=4,
        description="GPTQ 4-bit with 128 group size",
        group_size=128, tags=["gptq", "gpu"],
    ),
    "gptq-8bit": QuantMethod(
        name="gptq-8bit", format="gptq", bits=8,
        description="GPTQ 8-bit with 128 group size",
        group_size=128, tags=["gptq", "gpu"],
    ),
    "awq-4bit": QuantMethod(
        name="awq-4bit", format="awq", bits=4,
        description="AWQ 4-bit activation-aware quantization",
        group_size=128, tags=["awq", "gpu"],
    ),
    "gguf-q4_k_m": QuantMethod(
        name="gguf-q4_k_m", format="gguf", bits=4,
        description="GGUF Q4_K_M (medium 4-bit, k-quant)",
        tags=["gguf", "llama.cpp", "cpu"],
    ),
    "gguf-q5_k_m": QuantMethod(
        name="gguf-q5_k_m", format="gguf", bits=5,
        description="GGUF Q5_K_M (medium 5-bit, k-quant)",
        tags=["gguf", "llama.cpp", "cpu"],
    ),
    "gguf-q8_0": QuantMethod(
        name="gguf-q8_0", format="gguf", bits=8,
        description="GGUF Q8_0 (8-bit, highest GGUF quality)",
        tags=["gguf", "llama.cpp", "cpu"],
    ),
}


def get_method(name: str) -> QuantMethod | None:
    return METHODS.get(name.lower())


def list_methods(
    format_filter: str | None = None, max_bits: int | None = None
) -> list[QuantMethod]:
    methods = list(METHODS.values())
    if format_filter:
        methods = [m for m in methods if m.format == format_filter]
    if max_bits is not None:
        methods = [m for m in methods if m.bits <= max_bits]
    return sorted(methods, key=lambda m: m.bits)
