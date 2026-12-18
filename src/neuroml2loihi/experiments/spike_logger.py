"""Embedded-CPU spike logger for Loihi 2 hardware runs.

Records spikes with a C process on a Loihi 2 embedded CPU (LMT) instead of one
register probe per neuron read every step (``Sparse`` → ``Receiver`` →
``StateProbe``)::

    neurons ─► [Sparse ► relay LIF] ─► SpikeLogger (C, LMT) ──every K steps──► EventSink (Py)
                (only when needed)                                               appends to a file

The logger reads the LMT's hardware spike counters each step and sends only
``(step, index)`` events, batched every K steps and on the last step. On the
board it costs ~0.4 ms/step at N=868 against ~33 ms/step for the probes.

This module holds the parts that need no Lava (planning, decoding, the recorder
handle). The Lava processes and the C sources are in
:mod:`neuroml2loihi.backends.spike_logger.processes`, imported only when a
hardware run uses the logger.

Voltage: when ``record_voltage`` is on, the first logger is a
``CombinedLogger`` that also reads every neuron's ``v`` through a RefPort and
sends, each step, one message with every voltage and its group's spikes as a
bitmask (``combined_logger.c``). It needs no extra embedded core, so spikes and
voltage both fit with inputs on up to 1,736 neurons (voltage: <= MAX_V_WORDS).

Limits (Lava 0.7 / lava-loihi):
- one logger covers at most :data:`COUNTERS_PER_LOGGER` neurons (868);
- at most :data:`MAX_EMBEDDED_CORES` (3) C processes per chip, shared with the
  hardware input adapter (``PyToNxAdapter``), one per embedded core.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

logger = logging.getLogger(__name__)

#: Events per batch the C buffer holds; keep equal to MAX_CAPACITY in spike_logger.c.
MAX_CAPACITY = 512

try:  # Lava reserves counters below START and caps the counter index at COUNTERS_PER_EMBEDDED_CORE
    from lava.magma.compiler.subcompilers.constants import (
        COUNTERS_PER_EMBEDDED_CORE,
        EMBEDDED_CORE_COUNTER_START_INDEX,
        MAX_EMBEDDED_CORES_PER_CHIP,
    )

    COUNTERS_PER_LOGGER = (
        int(COUNTERS_PER_EMBEDDED_CORE) - int(EMBEDDED_CORE_COUNTER_START_INDEX) + 1
    )
    MAX_EMBEDDED_CORES = int(MAX_EMBEDDED_CORES_PER_CHIP)
except (ImportError, TypeError):  # no lava-loihi (or a docs mock): lava-loihi 0.7.0 values
    COUNTERS_PER_LOGGER = 868
    MAX_EMBEDDED_CORES = 3

#: Voltages one CombinedLogger reads; keep equal to MAX_V_WORDS in combined_logger.c.
MAX_V_WORDS = 2048
#: Spike-bit words of a CombinedLogger message; keep equal to MAX_S_WORDS in combined_logger.c.
MAX_S_WORDS = 64
#: Words per LMT → host channel packet (Lava's MESSAGE_SIZE_IN_C).
PACKET_WORDS = 128
#: Lava's default LMT ↔ host channel depth, in packets.
DEFAULT_CHANNEL_PACKETS = 64
#: compile_config key read by
#: :func:`~neuroml2loihi.backends.spike_logger.processes.install_lmt_out_channel_depth`:
#: depth (packets) of the LMT → host channels only.
LMT_OUT_CHANNEL_KEY = "n2l_lmt_out_channel_packets"

#: Row written by the sink for a batch that overflowed: (OVERFLOW_MARK, step).
OVERFLOW_MARK = -1

#: Assumed worst-case firing probability per neuron per step when sizing the flush interval.
DEFAULT_MAX_RATE = 0.02
MAX_FLUSH_INTERVAL = 100


@dataclass(frozen=True)
class LoggerPlan:
    """How the recorded neurons are split across loggers.

    Attributes:
        groups: Neuron indices per logger, in recording order.
        direct: Whether the loggers read ``neuron_process.s_out`` directly
            (only possible with one logger recording every neuron in order);
            otherwise each group goes through a ``Sparse`` selector and a relay LIF.
    """

    groups: list[list[int]]
    direct: bool


def plan_logger_groups(
    indices: list[int],
    num_neurons: int,
    *,
    embedded_cores_in_use: int = 0,
    force_relay: bool = False,
    max_per_logger: int = COUNTERS_PER_LOGGER,
    max_cores: int = MAX_EMBEDDED_CORES,
) -> LoggerPlan:
    """Split recorded neuron ``indices`` into logger groups of at most ``max_per_logger``.

    Args:
        indices: Recorded neuron indices, in output column order.
        num_neurons: Size of ``neuron_process``.
        embedded_cores_in_use: Embedded cores other C processes already take
            (1 when the hardware input ``PyToNxAdapter`` is present).
        force_relay: Use the Sparse + relay path even when direct is possible.
        max_per_logger: Spike counters one logger may use.
        max_cores: Embedded cores per chip available to C processes.

    Raises:
        ValueError: If the groups need more embedded cores than are free.
    """
    if not indices:
        return LoggerPlan(groups=[], direct=False)
    n_groups = math.ceil(len(indices) / max_per_logger)
    free = max_cores - embedded_cores_in_use
    if n_groups > free:
        raise ValueError(
            f"spike_recorder=logger: {len(indices)} recorded neurons need {n_groups} "
            f"loggers of <= {max_per_logger}, but only {free} of {max_cores} embedded "
            f"cores are free ({embedded_cores_in_use} used by other C processes). "
            f"Record fewer neurons or use spike_recorder=receiver."
        )
    size = math.ceil(len(indices) / n_groups)  # balance the groups
    groups = [list(indices[i : i + size]) for i in range(0, len(indices), size)]
    direct = (
        not force_relay
        and n_groups == 1
        and num_neurons <= max_per_logger
        and list(indices) == list(range(num_neurons))
    )
    return LoggerPlan(groups=groups, direct=direct)


def default_flush_interval(
    width: int, capacity: int = MAX_CAPACITY, max_rate: float = DEFAULT_MAX_RATE
) -> int:
    """Steps between flushes so ``width`` neurons at ``max_rate`` fit in ``capacity``."""
    per_step = max(1, math.ceil(width * max_rate))
    return int(min(MAX_FLUSH_INTERVAL, max(1, capacity // per_step)))


def message_size(capacity: int) -> int:
    """SpikeLogger message words: a header plus ``capacity`` (step, index) pairs."""
    return 1 + 2 * capacity


def spike_words(width: int) -> int:
    """32-bit words of one step's spike bitmask for ``width`` neurons."""
    return -(-width // 32)


def combined_message_words(n_v: int, width: int) -> int:
    """CombinedLogger message: sequence number, ``n_v`` voltages, spike bitmask."""
    return 1 + n_v + spike_words(width)


def message_packets(words: int) -> int:
    """Channel packets one message of ``words`` takes: a header plus the data packets."""
    return 1 + -(-words // PACKET_WORDS)


def channel_packets_for_run(num_steps: int, flush: int, message_words: int) -> int:
    """Channel depth (packets) that holds every message a logger sends in a run.

    The board overwrites a full LMT → host channel instead of waiting, and the
    host can fall behind (it drains ~146 messages/s), so a channel shorter than
    the run desynchronises Lava's broker (``header=<n>`` / ``NotImplementedError``).
    """
    return -(-num_steps // flush) * message_packets(message_words) + DEFAULT_CHANNEL_PACKETS


def read_spike_bits(path: Path, width: int) -> np.ndarray:
    """CombinedSink spike file → events ``(k, 2)`` of ``(step, index)``; row r is step r + 1."""
    path = Path(path)
    if not path.exists():
        return np.empty((0, 2), dtype=np.int64)
    words = np.fromfile(path, dtype="<u4").reshape(-1, spike_words(width))
    bits = ((words[:, :, None] >> np.arange(32, dtype=np.uint32)) & 1).reshape(len(words), -1)
    rows, cols = np.nonzero(bits[:, :width])
    return np.stack([rows + 1, cols], axis=1).astype(np.int64)


def read_event_file(path: Path) -> tuple[np.ndarray, list[int]]:
    """Read an EventSink file: ``(events (k, 2) of (step, index), overflowed batch steps)``."""
    path = Path(path)
    if not path.exists():
        return np.empty((0, 2), dtype=np.int64), []
    raw = np.fromfile(path, dtype="<i4").astype(np.int64).reshape(-1, 2)
    overflow = raw[:, 0] == OVERFLOW_MARK
    return raw[~overflow], raw[overflow, 1].tolist()


@dataclass
class LoggerGroup:
    """Recorder handle for one logger: stands in for the StateProbe in ``SpikeColumn``.

    Attributes:
        path: EventSink output file.
        width: Neurons this logger records.
        step_offset: Added to a logged step to get the Receiver-path payload row,
            so both recorders share one timestamp convention (a spike on update n
            lands in row n). Direct: 0. Relay (one extra hop): -1.
    """

    path: Path
    width: int
    step_offset: int
    bits: bool = False  # CombinedSink bitmask file instead of an EventSink event file
    events: int = field(default=0, init=False)
    overflow_steps: list[int] = field(default_factory=list, init=False)

    def matrix(self, num_steps: int) -> np.ndarray:
        """``(num_steps, width)`` 0/1 spike matrix, in the Receiver payload's row convention."""
        if self.bits:
            events, self.overflow_steps = read_spike_bits(self.path, self.width), []
        else:
            events, self.overflow_steps = read_event_file(self.path)
        self.events = len(events)
        if self.overflow_steps:
            logger.warning(
                "Spike logger %s overflowed in %d batch(es) (first at step %d): some "
                "spikes were dropped. Lower spike_logger_flush.",
                Path(self.path).name,
                len(self.overflow_steps),
                self.overflow_steps[0],
            )
        out = np.zeros((num_steps, self.width), dtype=np.int8)
        if len(events):
            rows = events[:, 0] + self.step_offset
            cols = events[:, 1]
            keep = (rows >= 0) & (rows < num_steps) & (cols >= 0) & (cols < self.width)
            out[rows[keep], cols[keep]] = 1
        return out


@dataclass
class VoltageLog:
    """Recorder handle for the voltages a CombinedLogger sends (stands in for the StateProbe).

    Attributes:
        path: CombinedSink voltage file: one row of ``n`` raw int32 per step.
        n: Neurons per row (all of ``neuron_process``).
        sink: The CombinedSink process (its ``steps_received`` / ``seq_errors`` Vars).
    """

    path: Path
    n: int
    sink: object = None
    steps_received: int | None = field(default=None, init=False)
    seq_errors: int | None = field(default=None, init=False)

    def matrix(self) -> np.ndarray:
        """``(steps, n)`` int64 voltages: the 24-bit register field, sign-extended.

        Equal to the hardware StateProbe's values (checked on the board at N1575,
        200 steps), so the same 2^6 scaling applies downstream.
        """
        p = Path(self.path)
        raw = np.fromfile(p, dtype="<i4") if p.exists() else np.zeros(0, dtype="<i4")
        v = (raw.astype(np.int64) & 0xFFFFFF).reshape(-1, self.n)
        return (v ^ 0x800000) - 0x800000

    def read_counters(self) -> None:
        """Copy the sink's counters (call while the runtime is still up)."""
        if self.sink is None:
            return
        for name in ("steps_received", "seq_errors"):
            try:
                setattr(self, name, int(np.asarray(getattr(self.sink, name).get()).reshape(-1)[0]))
            except Exception as e:  # noqa: BLE001 - diagnostics only
                logger.warning("Could not read CombinedSink.%s: %s", name, e)
