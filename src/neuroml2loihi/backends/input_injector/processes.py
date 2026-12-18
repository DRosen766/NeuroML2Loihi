"""Lava process for the packed spike injector (``packed_injector.c``). Needs lava-loihi.

:class:`PackedSpikeInjector` receives one bitmask of ``ceil(n / 32)`` int32
words per step (from :class:`~neuroml2loihi.inputs.sparse_source.PackedSpikeSource`)
and injects a binary spike into input axon ``i`` for each set bit; drop-in for
``PyToNxAdapter`` with 32x fewer words on the host -> LMT channel.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from lava.magma.core.decorator import implements, requires
from lava.magma.core.model.c.model import CLoihiProcessModel
from lava.magma.core.model.c.ports import CInPort, COutPort
from lava.magma.core.model.c.type import LavaCDataType, LavaCType
from lava.magma.core.process.ports.ports import InPort, OutPort
from lava.magma.core.process.process import AbstractProcess
from lava.magma.core.process.variable import Var
from lava.magma.core.resources import LMT
from lava.magma.core.sync.protocols.loihi_protocol import LoihiProtocol

from neuroml2loihi.inputs.sparse_source import MAX_PACKED_WORDS, packed_words

_HERE = Path(__file__).resolve().parent


class PackedSpikeInjector(AbstractProcess):
    """``inp``: ``batch x ceil(n / 32)`` packed words per message; ``out``: ``n`` binary spikes.

    Args:
        n: Number of inputs.
        batch: Steps per host message (``PackedSpikeSource(batch=...)``).
    """

    def __init__(self, *, n: int, batch: int = 1, **kwargs: Any) -> None:
        words = packed_words(n)
        if int(batch) < 1 or int(batch) * words > MAX_PACKED_WORDS:
            raise ValueError(f"{batch} x {words} words > MAX_WORDS {MAX_PACKED_WORDS}")
        super().__init__(**kwargs)
        self.inp = InPort(shape=(int(batch) * words,))
        self.batch = Var(shape=(1,), init=int(batch))
        self.out = OutPort(shape=(int(n),))


@implements(proc=PackedSpikeInjector, protocol=LoihiProtocol)
@requires(LMT)
class PackedSpikeInjectorCModel(CLoihiProcessModel):
    inp: CInPort = LavaCType(CInPort, d_type=LavaCDataType.INT32)
    out: COutPort = LavaCType(COutPort, d_type=LavaCDataType.INT32)
    batch: np.ndarray = LavaCType(np.ndarray, d_type=LavaCDataType.INT32)

    @property
    def source_file_name(self) -> str:
        return str(_HERE / "packed_injector.c")


#: Process -> model map merged into ``N2LLoihi2HwCfg.exception_proc_model_map``.
HW_PROC_MODELS = {PackedSpikeInjector: PackedSpikeInjectorCModel}
