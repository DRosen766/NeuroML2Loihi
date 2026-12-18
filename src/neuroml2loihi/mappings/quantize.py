"""Fixed-point conversion of physical mapping values to Lava state units.

Mapping functions return SI quantities (volts, decay fractions, steps). This
module turns them into Lava constructor arguments:

* **Simulator** (``backend="sim"``, floating-point ``Loihi2SimCfg`` models):
  ``du``/``dv`` stay fractions; voltages are multiplied by a scale ``S``
  (Lava units per volt). Weights are rounded to integers by the network, so
  ``S`` is chosen large enough that the smallest non-zero weight keeps at
  least :data:`SIM_MIN_WEIGHT_UNITS` units (rounding error <= 0.05 %).
* **Hardware** (``backend="hw"``, Loihi 2 bit-accurate registers):

  * ``du`` -> ``round(4096 du) - 1`` (the current decay has a +1 offset),
    ``dv`` -> ``round(4096 dv)``, both clipped to 12 bits;
  * ``v`` units per volt ``Sv`` is the largest scale that keeps
    ``vth = round(vth_volts Sv / 64) <= 131071`` (17 bits; the threshold is
    compared after a 6-bit left shift);
  * synaptic input is left-shifted by 6 bits, so a Dense weight ``m * 2**e``
    adds ``64 m 2**e`` to ``v``; each Dense gets one ``weight_exp`` so that
    the largest ``|m| <= 127``;
  * ``bias`` uses a 13-bit signed mantissa and a 3-bit exponent.

Every conversion is recorded in a :class:`QuantizationReport`, which the
experiment saves as ``quantization.json``. Large errors are logged as
warnings rather than hidden.

Weight matrices may be dense arrays or ``scipy.sparse`` matrices. A sparse
matrix is converted on its stored values only and keeps its sparsity
pattern, so a network's synapses are never expanded to ``N x N``.
"""

from __future__ import annotations

import logging
import math
from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np
import scipy.sparse as sp

logger = logging.getLogger(__name__)

__all__ = [
    "FixedPoint",
    "QuantizationReport",
    "SIM_DEFAULT_SCALE",
    "SIM_MIN_WEIGHT_UNITS",
    "plan_fixed_point",
]

#: Default simulator scale: 10 000 Lava units per mV.
SIM_DEFAULT_SCALE = 1e7
#: Minimum magnitude (units) of the smallest non-zero simulator weight.
SIM_MIN_WEIGHT_UNITS = 1000.0
#: Largest simulator weight magnitude kept below int32 overflow.
SIM_MAX_WEIGHT_UNITS = 2.0**30

HW_DECAY_UNITY = 4096
HW_DECAY_MAX = 4095
HW_VTH_MAX = 131071
HW_VTH_SHIFT = 6
HW_ACT_SHIFT = 6
HW_WEIGHT_MANT_MAX = 127
HW_WEIGHT_EXP_RANGE = (-8, 7)
HW_BIAS_MANT_MAX = 4095
HW_BIAS_EXP_RANGE = (0, 7)
HW_V_MAX = 2**23 - 1

#: Relative error above which a quantization warning is logged.
WARN_REL_ERROR = 0.01


@dataclass
class QuantizationReport:
    """Effective values and errors introduced by the fixed-point conversion."""

    backend: str
    v_scale: float
    entries: dict[str, dict[str, Any]] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)

    def add(self, name: str, target: Any, effective: Any, **extra: Any) -> None:
        """Record a converted quantity and warn on a large relative error."""
        rel = None
        if isinstance(target, int | float) and isinstance(effective, int | float):
            if target != 0 and math.isfinite(target) and math.isfinite(effective):
                rel = (effective - target) / target
        self.entries[name] = {"target": target, "effective": effective, "rel_error": rel, **extra}
        if rel is not None and abs(rel) > WARN_REL_ERROR:
            msg = (
                f"{self.backend} quantization of {name}: target {target:.6g}, "
                f"effective {effective:.6g} ({100 * rel:+.2f} %)"
            )
            self.warnings.append(msg)
            logger.warning(msg)

    def to_dict(self) -> dict[str, Any]:
        """JSON-serialisable form."""
        return _jsonable(asdict(self))


def _jsonable(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return [_jsonable(v) for v in value]
    if isinstance(value, np.ndarray):
        return _jsonable(value.tolist())
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return float(value)
    return value


@dataclass
class FixedPoint:
    """Scales and register conversions for one network.

    Attributes:
        backend: ``"sim"`` or ``"hw"``.
        v_scale: Lava ``v`` units per volt.
        report: The quantization report being filled.
    """

    backend: str
    v_scale: float
    report: QuantizationReport

    @property
    def weight_units_per_volt(self) -> float:
        """Dense weight units (before ``weight_exp``) per volt of ``u``."""
        if self.backend == "hw":
            return self.v_scale / 2**HW_ACT_SHIFT
        return self.v_scale

    # -- neuron -------------------------------------------------------------

    def neuron_params(self, physical: dict[str, Any], dt: float) -> dict[str, Any]:
        """Convert physical neuron parameters to Lava constructor kwargs."""
        out: dict[str, Any] = {}
        hw = self.backend == "hw"
        for key in ("du", "dv"):
            if key not in physical:
                continue
            frac = float(physical[key])
            if not hw:
                out[key] = frac
                continue
            offset = 1 if key == "du" else 0
            reg = int(np.clip(round(HW_DECAY_UNITY * frac) - offset, 0, HW_DECAY_MAX))
            out[key] = reg
            eff = (reg + offset) / HW_DECAY_UNITY
            self.report.add(
                key,
                frac,
                eff,
                register=reg,
                tau_target_s=_tau(frac, dt),
                tau_effective_s=_tau(eff, dt),
            )
        if "vth" in physical:
            vth = float(physical["vth"])
            if hw:
                mant = int(round(vth * self.v_scale / 2**HW_VTH_SHIFT))
                out["vth"] = int(np.clip(mant, 0, HW_VTH_MAX))
                self.report.add("vth", vth, out["vth"] * 2**HW_VTH_SHIFT / self.v_scale)
            else:
                out["vth"] = vth * self.v_scale
        if "v" in physical:
            v = np.asarray(physical["v"], dtype=float) * self.v_scale
            if hw:
                v = np.clip(np.rint(v), -HW_V_MAX, HW_V_MAX).astype(np.int32)
            out["v"] = v if v.ndim else (int(v) if hw else float(v))
        if "bias" in physical:
            bias = np.asarray(physical["bias"], dtype=float) * self.v_scale
            if hw:
                mant, exp = _bias_registers(bias)
                out["bias_mant"], out["bias_exp"] = mant, exp
                eff = np.asarray(mant, dtype=float) * 2.0 ** np.asarray(exp, dtype=float)
                tgt = float(np.max(np.abs(bias))) if bias.size else 0.0
                if tgt:
                    idx = int(np.argmax(np.abs(bias)))
                    self.report.add("bias", float(bias.ravel()[idx]), float(np.ravel(eff)[idx]))
            else:
                out["bias_mant"] = bias if bias.ndim else float(bias)
                out["bias_exp"] = 0
        if "refractory_period" in physical:
            out["refractory_period"] = int(physical["refractory_period"])
        return out

    # -- synapses -----------------------------------------------------------

    def weights(
        self, w_volts: Any, group: str, user_weight_exp: int | None = None
    ) -> tuple[Any, int | None]:
        """Convert a weight matrix in volts of ``u`` to Lava weights.

        Args:
            w_volts: Dense array or ``scipy.sparse`` matrix (converted on its
                stored values; the result is a CSR matrix with the same
                sparsity pattern).

        Returns:
            ``(int32 weights, weight_exp)``. ``weight_exp`` is ``None`` on the
            simulator unless the user set one.
        """
        if sp.issparse(w_volts):
            csr = sp.csr_matrix(w_volts, dtype=np.float64, copy=True)
            data, exp = self.weights(csr.data, group, user_weight_exp)
            return sp.csr_matrix((data, csr.indices, csr.indptr), shape=csr.shape), exp
        units = np.asarray(w_volts, dtype=np.float64) * self.weight_units_per_volt
        if self.backend != "hw":
            if user_weight_exp is not None:
                units = units / 2.0**user_weight_exp
            q = np.rint(units)
            self._report_weights(group, units, q)
            return q.astype(np.int32), user_weight_exp
        max_abs = float(np.max(np.abs(units))) if units.size else 0.0
        if user_weight_exp is not None:
            exp = int(user_weight_exp)
        elif max_abs == 0.0:
            exp = 0
        else:
            exp = int(math.ceil(math.log2(max_abs / HW_WEIGHT_MANT_MAX)))
            exp = int(np.clip(exp, *HW_WEIGHT_EXP_RANGE))
        mant = np.clip(np.rint(units / 2.0**exp), -HW_WEIGHT_MANT_MAX, HW_WEIGHT_MANT_MAX)
        self._report_weights(group, units, mant * 2.0**exp, weight_exp=exp)
        return mant.astype(np.int32), exp

    def _report_weights(self, group: str, target: np.ndarray, effective: np.ndarray, **extra):
        nz = target != 0
        if not np.any(nz):
            return
        rel = np.abs(effective[nz] - target[nz]) / np.abs(target[nz])
        worst = int(np.argmax(rel))
        self.report.add(
            f"weights.{group}",
            float(target[nz][worst]),
            float(effective[nz][worst]),
            max_rel_error=float(rel.max()),
            mean_rel_error=float(rel.mean()),
            nonzero=int(np.count_nonzero(nz)),
            **extra,
        )


def _tau(frac: float, dt: float) -> float | None:
    if frac <= 0 or frac >= 1:
        return None
    return -dt / math.log(1.0 - frac)


def _bias_registers(bias_units: np.ndarray) -> tuple[Any, Any]:
    flat = np.atleast_1d(bias_units)
    mant = np.zeros(flat.shape, dtype=np.int32)
    exps = np.zeros(flat.shape, dtype=np.int32)
    for i, b in enumerate(flat):
        exp = HW_BIAS_EXP_RANGE[0]
        while abs(b) / 2**exp > HW_BIAS_MANT_MAX and exp < HW_BIAS_EXP_RANGE[1]:
            exp += 1
        mant[i] = int(np.clip(round(b / 2**exp), -HW_BIAS_MANT_MAX, HW_BIAS_MANT_MAX))
        exps[i] = exp
    if np.ndim(bias_units) == 0:
        return int(mant[0]), int(exps[0])
    return mant.reshape(np.shape(bias_units)), exps.reshape(np.shape(bias_units))


def plan_fixed_point(
    backend: str, vth_volts: float | None, weights_volts: list[np.ndarray]
) -> FixedPoint:
    """Choose the voltage scale for a network.

    Args:
        backend: ``"sim"`` or ``"hw"``.
        vth_volts: Threshold relative to rest (volts), if the neuron has one.
        weights_volts: All synaptic/input weight matrices, in volts of ``u``
            (dense arrays or ``scipy.sparse`` matrices).
    """
    values = [w.data if sp.issparse(w) else np.asarray(w) for w in weights_volts]
    nonzero = [np.abs(w[w != 0]) for w in values if np.size(w)]
    nonzero = [w for w in nonzero if w.size]
    if backend == "hw":
        if vth_volts and vth_volts > 0:
            v_scale = math.floor(HW_VTH_MAX * 2**HW_VTH_SHIFT / vth_volts)
        else:
            v_scale = SIM_DEFAULT_SCALE
        report = QuantizationReport(backend="hw", v_scale=float(v_scale))
        return FixedPoint("hw", float(v_scale), report)

    v_scale = SIM_DEFAULT_SCALE
    if nonzero:
        smallest = float(min(w.min() for w in nonzero))
        largest = float(max(w.max() for w in nonzero))
        v_scale = max(v_scale, SIM_MIN_WEIGHT_UNITS / smallest)
        if largest * v_scale > SIM_MAX_WEIGHT_UNITS:
            v_scale = SIM_MAX_WEIGHT_UNITS / largest
            logger.warning(
                "Weights span %.3g..%.3g V; the smallest keeps only %.3g Lava units "
                "after int32 rounding",
                smallest,
                largest,
                smallest * v_scale,
            )
    report = QuantizationReport(backend="sim", v_scale=float(v_scale))
    return FixedPoint("sim", float(v_scale), report)
