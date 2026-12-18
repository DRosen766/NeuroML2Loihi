"""Input spikes grouped by step, without a dense inputs x steps raster (no Lava).

Brunel N12500 replays 37.5M input spikes over 12,000 steps from 12,500
sources. A dense raster is 150M cells (0.6 GB int32, 1.2 GB once Lava's
float ring buffer holds it) while the events themselves are 150 MB.
:func:`events_by_step` gives a CSR layout over steps that
:class:`neuroml2loihi.inputs.sparse_source.SparseSpikeSource` replays one
step at a time.
"""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np


def events_by_step(
    rows: Iterable[object], num_inputs: int, num_steps: int
) -> tuple[np.ndarray, np.ndarray]:
    """``(ptr, idx)``: inputs spiking at raster step ``s`` are ``idx[ptr[s]:ptr[s + 1]]``.

    Args:
        rows: Per-input step sequences (row ``i`` drives input ``i``); only
            the first ``num_inputs`` are used, missing rows are silent.
        num_inputs: Number of inputs (output vector length).
        num_steps: Raster length; steps outside ``[0, num_steps)`` are dropped,
            as in ``Experiment._build_spike_raster``.

    Returns:
        ``ptr`` int64 of length ``num_steps + 1`` and ``idx`` int32, sorted by
        step (input order kept within a step). Duplicate (step, input) events
        are kept; replay sets the output to 1 either way, like the raster.
    """
    arrays = []
    for i, row in enumerate(rows):
        if i >= num_inputs:
            break
        arrays.append(np.asarray(row, dtype=np.int64).ravel())
    lengths = np.fromiter((a.size for a in arrays), dtype=np.int64, count=len(arrays))
    if not lengths.sum():
        return np.zeros(num_steps + 1, dtype=np.int64), np.zeros(0, dtype=np.int32)
    steps = np.concatenate(arrays).astype(np.int32)
    del arrays
    ids = np.repeat(np.arange(len(lengths), dtype=np.int32), lengths)
    keep = (steps >= 0) & (steps < num_steps)
    if not keep.all():
        steps, ids = steps[keep], ids[keep]
    del keep
    order = np.argsort(steps, kind="stable")
    idx = ids[order]
    del ids, order
    ptr = np.zeros(num_steps + 1, dtype=np.int64)
    np.cumsum(np.bincount(steps, minlength=num_steps), out=ptr[1:])
    return ptr, idx


def raster_from_events(ptr: np.ndarray, idx: np.ndarray, num_inputs: int) -> np.ndarray:
    """Dense ``(num_inputs, num_steps)`` int32 raster from :func:`events_by_step` (tests)."""
    num_steps = ptr.size - 1
    out = np.zeros((num_inputs, num_steps), dtype=np.int32)
    steps = np.repeat(np.arange(num_steps), np.diff(ptr))
    out[idx, steps] = 1
    return out
