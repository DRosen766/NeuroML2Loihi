"""Tests for the fixed-point conversion (no Lava required)."""

import math

import numpy as np
import pytest

from neuroml2loihi.mappings.quantize import (
    HW_VTH_MAX,
    SIM_DEFAULT_SCALE,
    SIM_MIN_WEIGHT_UNITS,
    plan_fixed_point,
)


class TestSimulator:
    def test_default_scale_and_float_decays(self):
        fp = plan_fixed_point("sim", 0.02, [np.array([[0.0, 1e-3]])])
        assert fp.v_scale == SIM_DEFAULT_SCALE
        params = fp.neuron_params({"du": 0.25, "dv": 1e-3, "vth": 0.02, "v": 0.0}, 2.5e-5)
        assert params["du"] == 0.25
        assert params["dv"] == 1e-3
        assert params["vth"] == pytest.approx(0.02 * SIM_DEFAULT_SCALE)

    def test_scale_grows_to_resolve_smallest_weight(self):
        tiny = 5e-8  # volts
        fp = plan_fixed_point("sim", 0.02, [np.array([[tiny, 1e-4]])])
        assert fp.v_scale == pytest.approx(SIM_MIN_WEIGHT_UNITS / tiny)
        w, exp = fp.weights(np.array([[tiny, 1e-4]]), "recurrent")
        assert exp is None
        assert w.dtype == np.int32
        assert w[0, 0] == 1000

    def test_per_cell_bias_and_v(self):
        fp = plan_fixed_point("sim", 0.02, [])
        out = fp.neuron_params({"bias": np.array([0.0, 1e-5]), "v": np.array([0.0, 0.002])}, 1e-3)
        np.testing.assert_allclose(out["bias_mant"], [0.0, 1e-5 * SIM_DEFAULT_SCALE])
        np.testing.assert_allclose(out["v"], [0.0, 0.002 * SIM_DEFAULT_SCALE])
        assert out["bias_exp"] == 0


class TestHardware:
    def test_decay_registers_and_offsets(self):
        fp = plan_fixed_point("hw", 0.02, [])
        dt = 2.5e-5
        du = 1 - math.exp(-dt / 1e-4)  # 0.2212
        params = fp.neuron_params({"du": du, "dv": 1 - math.exp(-dt / 0.02)}, dt)
        assert params["du"] == round(4096 * du) - 1 == 905
        assert params["dv"] == 5
        rep = fp.report.entries["dv"]
        assert rep["tau_effective_s"] == pytest.approx(0.025e-3 / -math.log(1 - 5 / 4096))
        assert rep["tau_effective_s"] / 0.02 - 1 == pytest.approx(0.0234, abs=5e-4)

    def test_threshold_uses_full_17_bits(self):
        fp = plan_fixed_point("hw", 0.02, [])
        params = fp.neuron_params({"vth": 0.02}, 1e-3)
        assert params["vth"] == HW_VTH_MAX

    def test_c302_dv_quantization_is_reported(self):
        fp = plan_fixed_point("hw", 0.02, [])
        dv = 1 - math.exp(-2e-5 / 0.03)  # 4096 * dv = 2.73 -> 3
        params = fp.neuron_params({"dv": dv}, 2e-5)
        assert params["dv"] == 3
        assert fp.report.entries["dv"]["rel_error"] == pytest.approx(3 / 4096 / dv - 1)
        assert any("dv" in w for w in fp.report.warnings)

    def test_weight_exponent_keeps_mantissa_in_range(self):
        fp = plan_fixed_point("hw", 0.02, [])
        w_volts = np.array([[0.0, 2e-4], [-8e-4, 1e-5]])
        mant, exp = fp.weights(w_volts, "recurrent")
        assert np.max(np.abs(mant)) <= 127
        units = w_volts * fp.v_scale / 64
        assert exp == math.ceil(math.log2(np.max(np.abs(units)) / 127))
        np.testing.assert_allclose(mant * 2.0**exp, units, rtol=0.01, atol=2.0**exp)

    def test_user_weight_exp_wins(self):
        fp = plan_fixed_point("hw", 0.02, [])
        _, exp = fp.weights(np.array([[1e-4]]), "input", user_weight_exp=3)
        assert exp == 3

    def test_bias_mantissa_and_exponent(self):
        fp = plan_fixed_point("hw", 0.02, [])
        out = fp.neuron_params({"bias": 3.33e-5}, 2e-5)
        b_units = 3.33e-5 * fp.v_scale
        assert abs(out["bias_mant"]) <= 4095
        assert out["bias_mant"] * 2 ** out["bias_exp"] == pytest.approx(b_units, rel=2e-3)

    def test_report_is_json_serialisable(self):
        import json

        fp = plan_fixed_point("hw", 0.02, [])
        fp.neuron_params({"du": 0.1, "dv": 0.01, "vth": 0.02, "bias": np.array([1e-5, 0.0])}, 1e-3)
        fp.weights(np.array([[1e-4, -2e-4]]), "recurrent")
        json.dumps(fp.report.to_dict())


class TestSparseWeights:
    """Sparse matrices are converted on their stored values (no N x N expansion)."""

    W = np.array([[0.0, 2e-4, 0.0], [-8e-4, 0.0, 1e-5], [0.0, 0.0, 0.0]])

    @pytest.mark.parametrize("backend", ["sim", "hw"])
    def test_sparse_matches_dense_and_keeps_pattern(self, backend):
        import scipy.sparse as sp

        dense_fp = plan_fixed_point(backend, 0.02, [self.W])
        sparse_fp = plan_fixed_point(backend, 0.02, [sp.csr_matrix(self.W)])
        assert sparse_fp.v_scale == dense_fp.v_scale
        w_dense, exp_dense = dense_fp.weights(self.W, "recurrent")
        w_sparse, exp_sparse = sparse_fp.weights(sp.csr_matrix(self.W), "recurrent")
        assert sp.isspmatrix_csr(w_sparse)
        assert w_sparse.nnz == 3
        assert w_sparse.dtype == np.int32
        assert exp_sparse == exp_dense
        np.testing.assert_array_equal(w_sparse.toarray(), w_dense)
        assert (
            sparse_fp.report.entries["weights.recurrent"]
            == dense_fp.report.entries["weights.recurrent"]
        )

    def test_explicit_zero_entries_are_kept(self):
        import scipy.sparse as sp

        w = sp.csr_matrix((np.array([0.0, 1e-4]), (np.array([0, 1]), np.array([1, 0]))), (2, 2))
        out, _ = plan_fixed_point("sim", 0.02, [w]).weights(w, "recurrent")
        assert out.nnz == 2
