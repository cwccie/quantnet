"""Tests for quantization methods."""
from quantnet.methods import get_method, list_methods, METHODS


class TestMethods:
    def test_registry_populated(self):
        assert len(METHODS) >= 9

    def test_get_method(self):
        m = get_method("fp32")
        assert m is not None
        assert m.bits == 32

    def test_get_unknown(self):
        assert get_method("nonexistent") is None

    def test_memory_estimate(self, fp32_method, gptq4_method):
        fp32_mem = fp32_method.memory_estimate_gb(7.0)
        gptq4_mem = gptq4_method.memory_estimate_gb(7.0)
        assert fp32_mem > gptq4_mem
        assert gptq4_mem < fp32_mem / 4  # Should be ~8x smaller

    def test_compression_ratio(self, fp32_method, gptq4_method):
        assert fp32_method.compression_ratio() == 1.0
        assert gptq4_method.compression_ratio() == 8.0

    def test_list_methods_all(self):
        methods = list_methods()
        assert len(methods) >= 9

    def test_list_methods_filter_format(self):
        gguf = list_methods(format_filter="gguf")
        assert all(m.format == "gguf" for m in gguf)
        assert len(gguf) >= 3

    def test_list_methods_filter_bits(self):
        small = list_methods(max_bits=4)
        assert all(m.bits <= 4 for m in small)

    def test_to_dict(self, fp32_method):
        d = fp32_method.to_dict()
        assert d["name"] == "fp32"
        assert d["bits"] == 32
