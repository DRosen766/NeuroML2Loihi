"""Embedded-CPU spike logger: planning, event decoding, recorder wiring.

These need no Lava: the logger processes need lava-loihi and run only on the
board.
"""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("lava.magma.core.run_configs", reason="neuroml2loihi.experiments needs Lava")

from neuroml2loihi.experiments.experiment import Experiment, SpikeColumn, spike_probe_objects
from neuroml2loihi.experiments.spike_logger import (
    MAX_CAPACITY,
    OVERFLOW_MARK,
    LoggerGroup,
    default_flush_interval,
    plan_logger_groups,
    read_event_file,
)


# --------------------------------------------------------------------- planning
class TestPlan:
    def test_all_neurons_fit_one_logger_reads_s_out_directly(self):
        plan = plan_logger_groups(list(range(25)), 25)
        assert plan.direct
        assert plan.groups == [list(range(25))]

    def test_subset_needs_relay(self):
        plan = plan_logger_groups([3, 1, 4], 25)
        assert not plan.direct
        assert plan.groups == [[3, 1, 4]]

    def test_reordered_full_set_needs_relay(self):
        assert not plan_logger_groups([1, 0, 2], 3).direct

    def test_force_relay(self):
        assert not plan_logger_groups(list(range(25)), 25, force_relay=True).direct

    def test_split_into_balanced_groups_in_order(self):
        idx = list(range(1215))
        plan = plan_logger_groups(idx, 1215, max_per_logger=868)
        assert not plan.direct
        assert [len(g) for g in plan.groups] == [608, 607]
        assert sum(plan.groups, []) == idx

    def test_input_adapter_takes_an_embedded_core(self):
        idx = list(range(2000))
        with pytest.raises(ValueError, match="only 2 of 3 embedded cores are free"):
            plan_logger_groups(idx, 2000, embedded_cores_in_use=1, max_per_logger=868)

    def test_three_loggers_without_inputs(self):
        plan = plan_logger_groups(list(range(2600)), 2600, max_per_logger=868)
        assert len(plan.groups) == 3
        assert max(map(len, plan.groups)) <= 868

    def test_empty(self):
        assert plan_logger_groups([], 10).groups == []

    @pytest.mark.parametrize(
        ("width", "expected"),
        [(25, 100), (608, 39), (868, 28), (5000, 5)],
    )
    def test_flush_interval_fits_capacity_at_2_percent(self, width, expected):
        k = default_flush_interval(width, MAX_CAPACITY)
        assert k == expected
        assert np.ceil(width * 0.02) * k <= MAX_CAPACITY


# --------------------------------------------------------------------- decoding
def _write(path, rows):
    np.asarray(rows, dtype="<i4").tofile(path)


class TestDecode:
    def test_read_event_file_separates_overflow_rows(self, tmp_path):
        p = tmp_path / "g.i32"
        _write(p, [[5, 2], [7, 0], [OVERFLOW_MARK, 50], [9, 1]])
        events, overflow = read_event_file(p)
        assert events.tolist() == [[5, 2], [7, 0], [9, 1]]
        assert overflow == [50]

    def test_missing_file_means_no_spikes(self, tmp_path):
        events, overflow = read_event_file(tmp_path / "none.i32")
        assert events.shape == (0, 2)
        assert overflow == []

    def test_direct_matrix_matches_receiver_rows(self, tmp_path):
        # Logger (direct) logs the step a neuron spiked; the Receiver payload has
        # that spike in the same 0-based row (one-step lag). Last-step spikes fall off.
        p = tmp_path / "g.i32"
        _write(p, [[1, 0], [3, 2], [10, 1]])
        g = LoggerGroup(path=p, width=3, step_offset=0)
        m = g.matrix(num_steps=10)
        assert m.shape == (10, 3)
        assert np.argwhere(m).tolist() == [[1, 0], [3, 2]]
        assert g.events == 3
        assert g.overflow_steps == []

    def test_relay_matrix_shifts_one_step_back(self, tmp_path):
        p = tmp_path / "g.i32"
        _write(p, [[2, 0], [4, 2]])  # relay fires one step after the neuron
        m = LoggerGroup(path=p, width=3, step_offset=-1).matrix(num_steps=10)
        assert np.argwhere(m).tolist() == [[1, 0], [3, 2]]

    def test_overflow_is_reported(self, tmp_path, caplog):
        p = tmp_path / "g.i32"
        _write(p, [[1, 0], [OVERFLOW_MARK, 100]])
        g = LoggerGroup(path=p, width=1, step_offset=0)
        g.matrix(num_steps=200)
        assert g.overflow_steps == [100]
        assert "overflowed" in caplog.text


# --------------------------------------------------------------------- wiring
def test_spike_probe_objects_skip_logger_handles(tmp_path):
    probe = SimpleNamespace(post_run_callback=lambda *a: None)
    handle = LoggerGroup(path=tmp_path / "g.i32", width=2, step_offset=0)
    recorders = [
        (0, SpikeColumn(probe, 0, 1)),
        (1, SpikeColumn(handle, 0, 2)),
        (2, SpikeColumn(handle, 1, 2)),
    ]
    assert spike_probe_objects(recorders) == [probe]


def test_batched_spike_matrix_reads_logger_handle(tmp_path):
    p = tmp_path / "g.i32"
    _write(p, [[2, 1]])
    handle = LoggerGroup(path=p, width=2, step_offset=0)
    exp = Experiment.__new__(Experiment)
    exp.config = SimpleNamespace(num_steps=5)
    exp._spike_matrix_cache = {}
    train = exp._spike_train_for_neuron(SpikeColumn(handle, 1, 2))
    assert train.tolist() == [0, 0, 1, 0, 0]


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (None, "auto"),
        ("auto", "auto"),
        ("receiver", "receiver"),
        ("logger", "logger"),
        ("LOGGER", "logger"),
    ],
)
def test_spike_recorder_kind(value, expected):
    exp = Experiment.__new__(Experiment)
    params = {} if value is None else {"spike_recorder": value}
    exp.config = SimpleNamespace(get_parameter=lambda k, d=None: params.get(k, d))
    assert exp._spike_recorder_kind() == expected


def test_spike_recorder_kind_rejects_unknown():
    exp = Experiment.__new__(Experiment)
    exp.config = SimpleNamespace(get_parameter=lambda k, d=None: "monitor")
    with pytest.raises(ValueError, match="spike_recorder"):
        exp._spike_recorder_kind()


# --------------------------------------------------------------------- auto default
def _hw_experiment(monkeypatch, kind, logger_result, *, vkind=None, record_voltage=False,
                   voltage_fits=True):
    """Experiment whose logger build returns/raises ``logger_result``; Lava stubbed.

    With ``record_voltage``, a ``with_voltage=True`` build sets ``_voltage_log``
    (or raises RunError when not ``voltage_fits``); the StateProbe stub records
    what it was built on.
    """
    import sys
    import types

    receiver_mod = types.ModuleType("lava.proc.receiver.process")
    receiver_mod.Receiver = object
    monkeypatch.setitem(sys.modules, "lava.proc.receiver.process", receiver_mod)
    probe_mod = types.ModuleType("lava.utils.loihi2_state_probes")
    probe_mod.StateProbe = lambda var: ("probe", var)
    monkeypatch.setitem(sys.modules, "lava.utils.loihi2_state_probes", probe_mod)
    from neuroml2loihi.experiments.experiment import RunError

    exp = Experiment.__new__(Experiment)
    params = {} if kind is None else {"spike_recorder": kind}
    if vkind is not None:
        params["voltage_recorder"] = vkind
    exp.config = SimpleNamespace(get_parameter=lambda k, d=None: params.get(k, d))
    exp._spike_recorder_used = None
    exp._voltage_recorder_used = None
    exp._voltage_log = None
    exp._record_voltage = lambda: record_voltage
    exp.network = SimpleNamespace(neuron_process=SimpleNamespace(v="v-var"))
    exp.builds = []

    def build_logger(with_voltage=False):
        exp.builds.append(with_voltage)
        if isinstance(logger_result, Exception):
            raise logger_result
        if with_voltage:
            if not voltage_fits:
                raise RunError("voltage does not fit")
            exp._voltage_log = SimpleNamespace(matrix=lambda: None)
        return logger_result

    exp._build_logger_spike_recorders = build_logger
    exp._build_spike_recorders = lambda **kw: ["receiver-entry"]
    return exp


def test_auto_uses_logger_when_it_fits(monkeypatch):
    exp = _hw_experiment(monkeypatch, None, ["logger-entry"])
    spikes, voltage = exp._setup_hardware_recording()
    assert spikes == ["logger-entry"]
    assert voltage == []
    assert exp._spike_recorder_used == "logger"


def test_auto_falls_back_to_receiver_when_logger_does_not_fit(monkeypatch):
    from neuroml2loihi.experiments.experiment import RunError

    exp = _hw_experiment(monkeypatch, "auto", RunError("only 2 of 3 embedded cores are free"))
    spikes, _ = exp._setup_hardware_recording()
    assert spikes == ["receiver-entry"]
    assert exp._spike_recorder_used == "receiver"


def test_explicit_logger_does_not_fall_back(monkeypatch):
    from neuroml2loihi.experiments.experiment import RunError

    exp = _hw_experiment(monkeypatch, "logger", RunError("too many neurons"))
    with pytest.raises(RunError):
        exp._setup_hardware_recording()


def test_explicit_receiver_skips_logger(monkeypatch):
    exp = _hw_experiment(monkeypatch, "receiver", AssertionError("logger must not be built"))
    spikes, _ = exp._setup_hardware_recording()
    assert spikes == ["receiver-entry"]
    assert exp._spike_recorder_used == "receiver"


# --------------------------------------------------------------------- voltage recorder
@pytest.mark.parametrize(
    ("value", "expected"), [(None, "auto"), ("LOGGER", "logger"), ("probe", "probe")]
)
def test_voltage_recorder_kind(value, expected):
    exp = Experiment.__new__(Experiment)
    params = {} if value is None else {"voltage_recorder": value}
    exp.config = SimpleNamespace(get_parameter=lambda k, d=None: params.get(k, d))
    assert exp._voltage_recorder_kind() == expected


def test_voltage_recorder_kind_rejects_unknown():
    exp = Experiment.__new__(Experiment)
    exp.config = SimpleNamespace(get_parameter=lambda k, d=None: "receiver")
    with pytest.raises(ValueError, match="voltage_recorder"):
        exp._voltage_recorder_kind()


def test_auto_voltage_rides_on_the_spike_logger(monkeypatch):
    exp = _hw_experiment(monkeypatch, None, ["logger-entry"], record_voltage=True)
    spikes, voltage = exp._setup_hardware_recording()
    assert exp.builds == [True]
    assert spikes == ["logger-entry"]
    assert voltage == [exp._voltage_log]
    assert exp._voltage_recorder_used == "logger"


def test_auto_voltage_falls_back_to_probe_when_it_does_not_fit(monkeypatch):
    exp = _hw_experiment(monkeypatch, None, ["logger-entry"], record_voltage=True,
                         voltage_fits=False)
    spikes, voltage = exp._setup_hardware_recording()
    assert exp.builds == [True, False]  # spikes still on the logger
    assert spikes == ["logger-entry"]
    assert voltage == [("probe", "v-var")]
    assert exp._voltage_recorder_used == "probe"


def test_auto_voltage_uses_probe_with_the_receiver(monkeypatch):
    from neuroml2loihi.experiments.experiment import RunError

    exp = _hw_experiment(monkeypatch, None, RunError("too many neurons"), record_voltage=True)
    spikes, voltage = exp._setup_hardware_recording()
    assert spikes == ["receiver-entry"]
    assert voltage == [("probe", "v-var")]


def test_explicit_voltage_logger_does_not_fall_back(monkeypatch):
    from neuroml2loihi.experiments.experiment import RunError

    exp = _hw_experiment(monkeypatch, None, ["logger-entry"], vkind="logger",
                         record_voltage=True, voltage_fits=False)
    with pytest.raises(RunError):
        exp._setup_hardware_recording()


def test_probe_voltage_skips_the_combined_logger(monkeypatch):
    exp = _hw_experiment(monkeypatch, None, ["logger-entry"], vkind="probe", record_voltage=True)
    _, voltage = exp._setup_hardware_recording()
    assert exp.builds == [False]
    assert voltage == [("probe", "v-var")]


def test_voltage_probe_objects_skip_the_voltage_log():
    from neuroml2loihi.experiments.experiment import voltage_probe_objects
    from neuroml2loihi.experiments.spike_logger import VoltageLog

    probe = object()
    assert voltage_probe_objects([VoltageLog(path=Path("x"), n=1)]) == []
    assert voltage_probe_objects([probe]) == [probe]
    assert voltage_probe_objects(None) == []


def test_spike_bits_decode_to_events(tmp_path):
    from neuroml2loihi.experiments.spike_logger import read_spike_bits

    width = 40  # two words per step
    rows = np.zeros((3, 2), dtype="<u4")
    rows[0, 0] = 1 << 3          # step 1: neuron 3
    rows[2, 1] = 1 << (39 - 32)  # step 3: neuron 39
    rows[2, 0] = 1 << 31         # step 3: neuron 31 (sign bit of the int32 word)
    path = tmp_path / "g.bits"
    rows.tofile(path)
    events = read_spike_bits(path, width)
    assert sorted(map(tuple, events.tolist())) == [(1, 3), (3, 31), (3, 39)]


def test_bitmask_group_matrix_uses_the_step_offset(tmp_path):
    rows = np.zeros((4, 1), dtype="<u4")
    rows[1, 0] = 1 << 2  # step 2, neuron 2
    path = tmp_path / "g.bits"
    rows.tofile(path)
    m = LoggerGroup(path=path, width=5, step_offset=-1, bits=True).matrix(4)
    assert m.shape == (4, 5)
    assert m.sum() == 1
    assert m[1, 2] == 1


def test_voltage_log_sign_extends_24_bits(tmp_path):
    from neuroml2loihi.experiments.spike_logger import VoltageLog

    raw = np.array([[0, 256000, 0xFFFFFF], [0x800000, 5, -1]], dtype="<i4")  # -1 == 0xFFFFFFFF
    path = tmp_path / "v.i32"
    raw.tofile(path)
    v = VoltageLog(path=path, n=3).matrix()
    assert v.tolist() == [[0, 256000, -1], [-(1 << 23), 5, -1]]


def test_channel_holds_every_message_of_the_run():
    from neuroml2loihi.experiments.spike_logger import (
        channel_packets_for_run,
        combined_message_words,
        message_packets,
    )

    words = combined_message_words(1575, 788)
    assert words == 1 + 1575 + 25
    assert message_packets(words) == 14
    assert channel_packets_for_run(12000, 1, words) == 12000 * 14 + 64
    assert channel_packets_for_run(100, 32, 1025) == 4 * 10 + 64


def test_logger_compile_config_sizes_only_lmt_channels():
    from neuroml2loihi.experiments.spike_logger import LMT_OUT_CHANNEL_KEY

    exp = Experiment.__new__(Experiment)
    exp.config = SimpleNamespace(get_parameter=lambda k, d=None: d)
    exp._logger_channel_packets = []
    assert exp._logger_compile_config() is None
    exp._logger_channel_packets = [100, 1_512_064]
    cfg = exp._logger_compile_config()
    assert cfg == {LMT_OUT_CHANNEL_KEY: 1_512_064, "channel_slack": 16}
    assert "pypy_channel_size" not in cfg  # would size every Python channel too
