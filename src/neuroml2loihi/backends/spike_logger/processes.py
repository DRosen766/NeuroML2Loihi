"""Lava processes for the embedded-CPU spike logger. Needs lava-loihi.

- :class:`SpikeLogger`: C process on an embedded core (``spike_logger.c``).
- :class:`EventSink`: Python process that receives batches on the same schedule
  and appends ``(step, index)`` rows to a file (int32 little-endian pairs; a
  batch that overflowed adds a ``(OVERFLOW_MARK, step)`` row).
- :class:`CombinedLogger` / :class:`CombinedSink`: a SpikeLogger that also
  reads every neuron's ``v`` (RefPort) and sends both each step
  (``combined_logger.c``); the sink writes voltage rows and spike-bit rows.
- :func:`relay_population`: ``Sparse`` selector + LIF that fires once per input
  spike, used when the logger cannot read ``neuron_process.s_out`` directly.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import numpy as np
from lava.magma.core.decorator import implements, requires
from lava.magma.core.model.c.model import CLoihiProcessModel
from lava.magma.core.model.c.ports import CInPort, COutPort, CRefPort
from lava.magma.core.model.c.type import LavaCDataType, LavaCType
from lava.magma.core.model.py.model import PyLoihiProcessModel
from lava.magma.core.model.py.ports import PyInPort
from lava.magma.core.model.py.type import LavaPyType
from lava.magma.core.process.ports.ports import InPort, OutPort, RefPort
from lava.magma.core.process.process import AbstractProcess
from lava.magma.core.process.variable import Var
from lava.magma.core.resources import CPU, LMT
from lava.magma.core.sync.protocols.loihi_protocol import LoihiProtocol

from neuroml2loihi.experiments.spike_logger import (
    LMT_OUT_CHANNEL_KEY,
    MAX_CAPACITY,
    MAX_S_WORDS,
    MAX_V_WORDS,
    OVERFLOW_MARK,
    combined_message_words,
    message_size,
    spike_words,
)

logger = logging.getLogger(__name__)

_HERE = Path(__file__).resolve().parent
OVERFLOW_BIT = 1 << 31

#: Relay LIF: u and v forget each step, so it fires exactly on steps with input.
RELAY_WEIGHT = 127
RELAY_LIF_PARAMS = {"du": 4095, "dv": 4095, "vth": 1, "bias_mant": 0, "bias_exp": 0}


def _is_flush_step(time_step: int, flush_interval: int, num_steps: int) -> bool:
    return time_step % flush_interval == 0 or time_step == num_steps


class SpikeLogger(AbstractProcess):
    """Logs binary spikes of ``shape`` neurons as batched (step, index) events."""

    def __init__(self, *, shape: tuple[int, ...], capacity: int, flush_interval: int,
                 num_steps: int, **kwargs: Any) -> None:
        if not 1 <= capacity <= MAX_CAPACITY:
            raise ValueError(f"capacity must be in 1..{MAX_CAPACITY}, got {capacity}")
        super().__init__(shape=shape, **kwargs)
        self.inp = InPort(shape=shape)
        self.out = OutPort(shape=(message_size(capacity),))
        self.capacity = Var(shape=(1,), init=capacity)
        self.flush_interval = Var(shape=(1,), init=flush_interval)
        self.num_steps = Var(shape=(1,), init=num_steps)


@implements(proc=SpikeLogger, protocol=LoihiProtocol)
@requires(LMT)
class SpikeLoggerCModel(CLoihiProcessModel):
    inp: CInPort = LavaCType(CInPort, d_type=LavaCDataType.INT32)
    out: COutPort = LavaCType(COutPort, d_type=LavaCDataType.INT32)
    capacity: np.ndarray = LavaCType(np.ndarray, d_type=LavaCDataType.INT32)
    flush_interval: np.ndarray = LavaCType(np.ndarray, d_type=LavaCDataType.INT32)
    num_steps: np.ndarray = LavaCType(np.ndarray, d_type=LavaCDataType.INT32)

    @property
    def source_file_name(self) -> str:
        return str(_HERE / "spike_logger.c")


class EventSink(AbstractProcess):
    """Receives SpikeLogger batches and appends events to the file ``path``."""

    def __init__(self, *, capacity: int, flush_interval: int, num_steps: int, path: str,
                 **kwargs: Any) -> None:
        super().__init__(path=str(path), **kwargs)
        self.inp = InPort(shape=(message_size(capacity),))
        self.flush_interval = Var(shape=(1,), init=flush_interval)
        self.num_steps = Var(shape=(1,), init=num_steps)


@implements(proc=EventSink, protocol=LoihiProtocol)
@requires(CPU)
class PyEventSinkModel(PyLoihiProcessModel):
    inp: PyInPort = LavaPyType(PyInPort.VEC_DENSE, np.int32)
    flush_interval: np.ndarray = LavaPyType(np.ndarray, np.int32)
    num_steps: np.ndarray = LavaPyType(np.ndarray, np.int32)

    def post_guard(self) -> bool:
        # Must match the C side's flush schedule, or one side blocks.
        return _is_flush_step(self.time_step, int(self.flush_interval[0]), int(self.num_steps[0]))

    def run_post_mgmt(self) -> None:
        msg = self.inp.recv().astype(np.int64) & 0xFFFFFFFF
        header = int(msg[0])
        k = header & ~OVERFLOW_BIT
        rows = msg[1 : 1 + 2 * k].reshape(-1, 2)
        if header & OVERFLOW_BIT:
            rows = np.vstack([rows, [[OVERFLOW_MARK, self.time_step]]])
        if len(rows):
            with open(self.proc_params["path"], "ab") as f:
                f.write(rows.astype("<i4").tobytes())


class CombinedLogger(AbstractProcess):
    """Spikes of ``shape`` neurons (``inp``) plus ``n_v`` voltages (``ref``), one message per step.

    Connect ``ref`` with ``ref.connect_var(neuron_process.v)``. Do not put it in
    an nc sync domain with the neurons (that broke the host channel on the board).
    """

    def __init__(self, *, shape: tuple[int, ...], n_v: int, **kwargs: Any) -> None:
        width = int(np.prod(shape))
        if not 1 <= n_v <= MAX_V_WORDS:
            raise ValueError(f"n_v must be in 1..{MAX_V_WORDS}, got {n_v}")
        if spike_words(width) > MAX_S_WORDS:
            raise ValueError(f"spike group of {width} > {32 * MAX_S_WORDS} neurons")
        super().__init__(shape=shape, **kwargs)
        self.inp = InPort(shape=shape)
        self.ref = RefPort(shape=(n_v,))
        self.out = OutPort(shape=(combined_message_words(n_v, width),))


@implements(proc=CombinedLogger, protocol=LoihiProtocol)
@requires(LMT)
class CombinedLoggerCModel(CLoihiProcessModel):
    inp: CInPort = LavaCType(CInPort, d_type=LavaCDataType.INT32)
    ref: CRefPort = LavaCType(CRefPort, LavaCDataType.INT32)
    out: COutPort = LavaCType(COutPort, d_type=LavaCDataType.INT32)

    @property
    def source_file_name(self) -> str:
        return str(_HERE / "combined_logger.c")


class CombinedSink(AbstractProcess):
    """Receives a CombinedLogger message every step; appends the ``n_v`` voltages
    to ``v_path`` and the spike bitmask to ``s_path`` (int32 little endian)."""

    def __init__(self, *, n_v: int, width: int, v_path: str, s_path: str, **kwargs: Any) -> None:
        super().__init__(v_path=str(v_path), s_path=str(s_path), **kwargs)
        self.inp = InPort(shape=(combined_message_words(n_v, width),))
        self.n_v = Var(shape=(1,), init=n_v)
        self.steps_received = Var(shape=(1,), init=0)
        self.seq_errors = Var(shape=(1,), init=0)  # messages whose sequence number was not the next


@implements(proc=CombinedSink, protocol=LoihiProtocol)
@requires(CPU)
class PyCombinedSinkModel(PyLoihiProcessModel):
    inp: PyInPort = LavaPyType(PyInPort.VEC_DENSE, np.int32)
    n_v: np.ndarray = LavaPyType(np.ndarray, np.int32)
    steps_received: np.ndarray = LavaPyType(np.ndarray, np.int32)
    seq_errors: np.ndarray = LavaPyType(np.ndarray, np.int32)

    def post_guard(self) -> bool:
        return True  # one message every step

    def run_post_mgmt(self) -> None:
        msg = np.asarray(self.inp.recv())
        if (int(msg[0]) & 0xFFFFFFFF) != int(self.steps_received[0]) & 0xFFFFFFFF:
            self.seq_errors[0] += 1
        self.steps_received[0] += 1
        n_v = int(self.n_v[0])
        with open(self.proc_params["v_path"], "ab") as f:
            f.write(msg[1 : 1 + n_v].astype("<i4").tobytes())
        with open(self.proc_params["s_path"], "ab") as f:
            f.write(msg[1 + n_v :].astype("<i4").tobytes())


def install_lmt_out_channel_depth() -> None:
    """Size only the logger → sink channels from ``compile_config[LMT_OUT_CHANNEL_KEY]``.

    ``pypy_channel_size`` sizes every Python port's channel, and each endpoint
    builds a Python list with one numpy view per slot, so a whole run's depth
    (1.5M slots at N12500 x 12k steps) on every port exhausts host memory.
    Only the logger's C → Python channel needs it (the board overwrites a
    full LMT → host channel). This wraps
    ``ChannelBuildersFactory.from_channel_map`` and, for C → Python channels
    whose source is a logger process, sets both port initializers' ``size``
    to the depth. Both ends stay equal, as Lava expects (the LMT → host
    channel the broker creates takes the same ``size``); every other channel
    keeps ``pypy_channel_size`` (Lava default 64). Idempotent.

    (Sizing only the broker's LMT channel while the paired Python port kept
    64 slots hung the run before step 1 on the board, 2026-12-05.)
    """
    from lava.magma.compiler.subcompilers.channel_builders_factory import (
        ChannelBuildersFactory,
    )

    if getattr(ChannelBuildersFactory.from_channel_map, "_n2l_out_depth", False):
        return
    original = ChannelBuildersFactory.from_channel_map
    loggers = (SpikeLogger, CombinedLogger)

    def from_channel_map(self, channel_map, compile_config):
        builders = original(self, channel_map, compile_config)
        depth = (compile_config or {}).get(LMT_OUT_CHANNEL_KEY)
        if depth:
            deepened = 0
            for b in builders:
                src_pi = getattr(b, "src_port_initializer", None)
                dst_pi = getattr(b, "dst_port_initializer", None)
                src = getattr(b, "src_process", None)
                if isinstance(src, loggers) and src_pi and dst_pi:
                    src_pi.size = max(int(src_pi.size), int(depth))
                    dst_pi.size = max(int(dst_pi.size), int(depth))
                    deepened += 1
                    logger.debug(
                        "channel depth: %s.%s -> %s.%s size %s/%s",
                        type(src).__name__,
                        src_pi.name,
                        type(getattr(b, "dst_process", None)).__name__,
                        dst_pi.name,
                        src_pi.size,
                        dst_pi.size,
                    )
            if deepened:
                logger.info("Logger channel depth: %d channel(s) set to %d", deepened, depth)
            else:
                logger.warning("Logger channel depth: no logger channel found; it stays shallow")
        return builders

    from_channel_map._n2l_out_depth = True
    ChannelBuildersFactory.from_channel_map = from_channel_map


def relay_population(selector: Any) -> tuple[Any, Any]:
    """``Sparse(selector * RELAY_WEIGHT)`` → LIF relay of ``selector.shape[0]`` neurons.

    Each relay neuron fires on the step its input arrives, one step after the
    source neuron (the same hop as the Receiver path). Returns ``(sparse, relay)``;
    connect ``source.s_out → sparse.s_in`` and read ``relay.s_out``.
    """
    from lava.proc.lif.process import LIF
    from lava.proc.sparse.process import Sparse

    sparse = Sparse(weights=selector * RELAY_WEIGHT)
    relay = LIF(shape=(selector.shape[0],), **RELAY_LIF_PARAMS)
    sparse.a_out.connect(relay.a_in)
    return sparse, relay


#: Process → model map merged into ``N2LLoihi2HwCfg.exception_proc_model_map``.
HW_PROC_MODELS = {
    SpikeLogger: SpikeLoggerCModel,
    EventSink: PyEventSinkModel,
    CombinedLogger: CombinedLoggerCModel,
    CombinedSink: PyCombinedSinkModel,
}
