"""Tests for hardware profiles."""
from quantnet.profiles import get_profile, list_profiles, estimate_fit


class TestProfiles:
    def test_registry(self):
        profiles = list_profiles()
        assert len(profiles) >= 5

    def test_get_profile(self):
        p = get_profile("t4-16gb")
        assert p is not None
        assert p.memory_gb == 16

    def test_can_fit(self):
        p = get_profile("a100-80gb")
        assert p.can_fit_model(50.0)
        assert not p.can_fit_model(100.0)

    def test_estimate_fit_7b_fp32(self):
        result = estimate_fit(7.0, "fp32", "t4-16gb")
        assert not result["fits"]  # 7B FP32 ~ 33.6 GB, T4 = 16 GB

    def test_estimate_fit_7b_gptq4(self):
        result = estimate_fit(7.0, "gptq-4bit", "t4-16gb")
        assert result["fits"]  # 7B GPTQ-4 ~ 4.2 GB, T4 = 16 GB

    def test_mi50_profile(self):
        p = get_profile("mi50-32gb")
        assert p.memory_gb == 32
        assert p.vendor == "amd"
