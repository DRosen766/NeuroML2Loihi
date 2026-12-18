"""Sparse input spike source for hardware runs (replaces Lava's dense ``RingBuffer``).

``lava.proc.io.source.RingBuffer`` holds the whole ``inputs x steps`` raster
(as float64 with the model Lava selects on hardware). This process holds the
events grouped by step (:func:`~neuroml2loihi.inputs.sparse_events.events_by_step`)
and builds only the current step's vector, emitted on ``s_out`` exactly as
``RingBuffer`` emits raster column ``time_step - 1``.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from lava.magma.core.decorator import implements, requires, tag
from lava.magma.core.model.py.model import PyLoihiProcessModel
from lava.magma.core.model.py.ports import PyOutPort
from lava.magma.core.model.py.type import LavaPyType
from lava.magma.core.process.ports.ports import OutPort
from lava.magma.core.process.process import AbstractProcess
from lava.magma.core.process.variable import Var
from lava.magma.core.resources import CPU
from lava.magma.core.sync.protocols.loihi_protocol import LoihiProtocol


class SparseSpikeSource(AbstractProcess):
    """Emits a 0/1 vector of ``num_inputs`` per step from step-grouped events.

    Args:
        ptr: int64, length ``num_steps + 1``; step ``s`` events are
            ``idx[ptr[s]:ptr[s + 1]]``.
        idx: int32 input indices.
        num_inputs: Output vector length.
    """

    def __init__(self, *, ptr: np.ndarray, idx: np.ndarray, num_inputs: int, **kwargs: Any):
        super().__init__(**kwargs)
        idx = np.asarray(idx, dtype=np.int32)
        if idx.size == 0:  # a Var needs a non-empty shape; ptr makes every step empty
            idx = np.zeros(1, dtype=np.int32)
        self.ptr = Var(shape=(int(ptr.size),), init=np.asarray(ptr, dtype=np.int64))
        self.idx = Var(shape=(int(idx.size),), init=idx)
        self.n = Var(shape=(1,), init=int(num_inputs))
        self.s_out = OutPort(shape=(int(num_inputs),))


@implements(proc=SparseSpikeSource, protocol=LoihiProtocol)
@requires(CPU)
@tag("floating_pt")
class PySparseSpikeSourceModel(PyLoihiProcessModel):
    """Float output, matching the ``RingBuffer`` model used with ``PyToNxAdapter`` so far."""

    s_out: PyOutPort = LavaPyType(PyOutPort.VEC_DENSE, float)
    ptr: np.ndarray = LavaPyType(np.ndarray, np.int64)
    idx: np.ndarray = LavaPyType(np.ndarray, np.int32)
    n: np.ndarray = LavaPyType(np.ndarray, np.int32)

    def run_spk(self) -> None:
        out = np.zeros(int(self.n[0]), dtype=float)
        s = self.time_step - 1
        if s + 1 < self.ptr.size:
            out[self.idx[self.ptr[s] : self.ptr[s + 1]]] = 1.0
        self.s_out.send(out)


#: Words the embedded injector can buffer (``MAX_WORDS`` in packed_injector.c).
MAX_PACKED_WORDS = 3456


def packed_words(num_inputs: int) -> int:
    """Bitmask length in 32-bit words for ``num_inputs`` inputs."""
    return -(-int(num_inputs) // 32)


def pack_step(ids: np.ndarray, num_inputs: int) -> np.ndarray:
    """int32 bitmask: bit ``i % 32`` of word ``i // 32`` set for each input id in ``ids``."""
    words = np.zeros(packed_words(num_inputs), dtype=np.uint32)
    ids = np.asarray(ids, dtype=np.int64)
    np.bitwise_or.at(words, ids >> 5, (np.uint32(1) << (ids & 31).astype(np.uint32)))
    return words.view(np.int32)


class PackedSpikeSource(AbstractProcess):
    """Like :class:`SparseSpikeSource`, but emits the step's spikes as a bitmask.

    ``s_out`` has ``batch * ceil(num_inputs / 32)`` int32 words; connect it to
    :class:`~neuroml2loihi.backends.input_injector.processes.PackedSpikeInjector`
    with the same ``batch``. With ``batch = K`` the source sends only on steps
    1, K + 1, 2K + 1, ...: one message with the bitmasks of the next K steps
    (steps past the end are empty). The host -> embedded-CPU channel costs
    ~20 ms per message plus ~4 ms per 128-word packet on the board (Brunel
    N3425 via PyToNxAdapter, 27 packets/step: 7.4 steps/s; packed, 1
    packet/step: ~50 steps/s at most), so batching cuts the per-step cost.
    """

    def __init__(
        self, *, ptr: np.ndarray, idx: np.ndarray, num_inputs: int, batch: int = 1, **kwargs: Any
    ):
        batch = int(batch)
        if batch < 1 or batch * packed_words(num_inputs) > MAX_PACKED_WORDS:
            words = packed_words(num_inputs)
            raise ValueError(f"batch {batch} x {words} words > {MAX_PACKED_WORDS}")
        super().__init__(**kwargs)
        idx = np.asarray(idx, dtype=np.int32)
        if idx.size == 0:
            idx = np.zeros(1, dtype=np.int32)
        self.ptr = Var(shape=(int(ptr.size),), init=np.asarray(ptr, dtype=np.int64))
        self.idx = Var(shape=(int(idx.size),), init=idx)
        self.n = Var(shape=(1,), init=int(num_inputs))
        self.batch = Var(shape=(1,), init=batch)
        self.s_out = OutPort(shape=(batch * packed_words(num_inputs),))


@implements(proc=PackedSpikeSource, protocol=LoihiProtocol)
@requires(CPU)
@tag("fixed_pt")
class PyPackedSpikeSourceModel(PyLoihiProcessModel):
    s_out: PyOutPort = LavaPyType(PyOutPort.VEC_DENSE, np.int32)
    ptr: np.ndarray = LavaPyType(np.ndarray, np.int64)
    idx: np.ndarray = LavaPyType(np.ndarray, np.int32)
    n: np.ndarray = LavaPyType(np.ndarray, np.int32)
    batch: np.ndarray = LavaPyType(np.ndarray, np.int32)

    def run_spk(self) -> None:
        k = int(self.batch[0])
        s0 = self.time_step - 1
        if s0 % k:
            return  # sent with the batch that started at step s0 - s0 % k
        n = int(self.n[0])
        parts = []
        for s in range(s0, s0 + k):
            ids = self.idx[self.ptr[s] : self.ptr[s + 1]] if s + 1 < self.ptr.size else ()
            parts.append(pack_step(ids, n))
        self.s_out.send(np.concatenate(parts))


#: Process -> model map merged into ``N2LLoihi2HwCfg.exception_proc_model_map``.
HW_PROC_MODELS = {
    SparseSpikeSource: PySparseSpikeSourceModel,
    PackedSpikeSource: PyPackedSpikeSourceModel,
}
