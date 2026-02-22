"""Hardware profiles for memory estimation."""
from __future__ import annotations
from dataclasses import dataclass


@dataclass
class HardwareProfile:
    """GPU/CPU hardware specification."""
    name: str
    memory_gb: float
    compute_type: str  # gpu, cpu
    vendor: str  # nvidia, amd, intel, generic
    fp16_tflops: float = 0.0
    int8_tops: float = 0.0
    description: str = ""

    def can_fit_model(self, model_memory_gb: float) -> bool:
        return model_memory_gb <= self.memory_gb * 0.9  # 90% usable

    def memory_headroom_gb(self, model_memory_gb: float) -> float:
        return self.memory_gb - model_memory_gb


PROFILES: dict[str, HardwareProfile] = {
    "a100-80gb": HardwareProfile(
        name="A100-80GB", memory_gb=80, compute_type="gpu", vendor="nvidia",
        fp16_tflops=312, int8_tops=624, description="NVIDIA A100 80GB SXM",
    ),
    "rtx-4090-24gb": HardwareProfile(
        name="RTX-4090-24GB", memory_gb=24, compute_type="gpu", vendor="nvidia",
        fp16_tflops=165, int8_tops=661, description="NVIDIA RTX 4090",
    ),
    "t4-16gb": HardwareProfile(
        name="T4-16GB", memory_gb=16, compute_type="gpu", vendor="nvidia",
        fp16_tflops=65, int8_tops=130, description="NVIDIA T4 (Colab free tier)",
    ),
    "mi50-32gb": HardwareProfile(
        name="MI50-32GB", memory_gb=32, compute_type="gpu", vendor="amd",
        fp16_tflops=26.5, description="AMD Instinct MI50 32GB",
    ),
    "cpu-only": HardwareProfile(
        name="CPU-only", memory_gb=64, compute_type="cpu", vendor="generic",
        description="Generic CPU with 64GB RAM",
    ),
}


def get_profile(name: str) -> HardwareProfile | None:
    return PROFILES.get(name.lower())


def list_profiles() -> list[HardwareProfile]:
    return list(PROFILES.values())


def estimate_fit(model_params_b: float, method_name: str, profile_name: str) -> dict:
    """Estimate if a model fits on hardware with given quantization."""
    from quantnet.methods import get_method

    method = get_method(method_name)
    profile = get_profile(profile_name)
    if not method or not profile:
        return {"error": "Unknown method or profile"}

    mem_gb = method.memory_estimate_gb(model_params_b)
    fits = profile.can_fit_model(mem_gb)
    return {
        "model_params_b": model_params_b,
        "method": method.name,
        "bits": method.bits,
        "estimated_memory_gb": round(mem_gb, 2),
        "hardware": profile.name,
        "hardware_memory_gb": profile.memory_gb,
        "fits": fits,
        "headroom_gb": round(profile.memory_headroom_gb(mem_gb), 2),
    }
