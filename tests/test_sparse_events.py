"""events_by_step reproduces Experiment._build_spike_raster without a dense raster."""

import numpy as np

from neuroml2loihi.inputs.sparse_events import events_by_step, raster_from_events


def _dense(rows, num_inputs, num_steps):
    out = np.zeros((num_inputs, num_steps), dtype=np.int32)
    for i, row in enumerate(list(rows)[:num_inputs]):
        s = np.asarray(row, dtype=np.int64).ravel()
        out[i, s[(s >= 0) & (s < num_steps)]] = 1
    return out


def test_matches_dense_raster_random():
    rng = np.random.default_rng(0)
    num_inputs, num_steps = 57, 300
    rows = [
        np.sort(rng.integers(-5, num_steps + 5, size=rng.integers(0, 40))).astype(np.int32)
        for _ in range(num_inputs + 3)  # extra rows beyond num_inputs are ignored
    ]
    rows[3] = np.array([7, 7, 7], dtype=np.int32)  # duplicates
    rows[4] = []
    ptr, idx = events_by_step(rows, num_inputs, num_steps)
    assert ptr.dtype == np.int64
    assert idx.dtype == np.int32
    assert ptr.shape == (num_steps + 1,)
    assert ptr[-1] == idx.size
    np.testing.assert_array_equal(
        raster_from_events(ptr, idx, num_inputs), _dense(rows, num_inputs, num_steps)
    )


def test_within_step_input_order_and_replay_vector():
    rows = [[2, 0], [0], [], [2]]
    ptr, idx = events_by_step(rows, 4, 3)
    assert ptr.tolist() == [0, 2, 2, 4]
    assert idx.tolist() == [0, 1, 0, 3]  # step 0: inputs 0, 1; step 2: inputs 0, 3


def test_no_events_and_fewer_rows():
    ptr, idx = events_by_step([], 3, 5)
    assert ptr.tolist() == [0] * 6
    assert idx.size == 0
    ptr, idx = events_by_step([[1]], 3, 5)  # rows for inputs 1, 2 missing: silent
    assert idx.tolist() == [0]
    assert ptr.tolist() == [0, 0, 1, 1, 1, 1]


def test_pack_step_bit_layout():
    import pytest

    pytest.importorskip("lava.magma.core.process.process")
    from neuroml2loihi.inputs.sparse_source import pack_step, packed_words

    assert packed_words(3425) == 108
    assert packed_words(32) == 1
    assert packed_words(33) == 2
    w = pack_step(np.array([0, 31, 32, 3424]), 3425).view(np.uint32)
    assert w.shape == (108,)
    assert w[0] == (1 | (1 << 31))
    assert w[1] == 1
    assert w[107] == 1 << (3424 % 32)
    assert int(np.unpackbits(w.view(np.uint8)).sum()) == 4
    assert not pack_step(np.array([], dtype=np.int32), 40).any()
