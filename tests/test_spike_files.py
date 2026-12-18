"""Shared spike-file input: reader, attachment and reference loader (no Lava)."""

import hashlib
from pathlib import Path

import networkx as nx
import numpy as np
import pytest

from neuroml2loihi.exceptions import ParseError
from neuroml2loihi.inputs import attach_spike_files, load_time_id, sha256_file
from neuroml2loihi.mappings.builtins import quantize_steps
from neuroml2loihi.reference import load_reference_run

FIXTURE = Path(__file__).parent / "fixtures" / "brunel_exp_n25"


def _write(tmp_path, text, name="x.input_spikes"):
    p = tmp_path / name
    p.write_text(text)
    return p


class TestLoadTimeId:
    def test_reads_neuron_output_with_float_noise(self, tmp_path):
        p = _write(
            tmp_path,
            "5e-05\t3\n5e-05\t4\n7.5e-05\t4\n9.999999999999999e-05\t0\n0.00012499999999999998\t0\n",
        )
        trains = load_time_id(p)
        assert sorted(trains) == [0, 3, 4]
        np.testing.assert_allclose(trains[4], [5e-05, 7.5e-05])
        # Round-to-nearest puts NEURON's float noise on the right step (floor would not).
        steps, stats = quantize_steps(trains[0], 2.5e-5)
        assert steps.tolist() == [4, 5]
        assert stats["off_grid"] == 0

    def test_empty_file_means_no_spikes(self, tmp_path):
        assert load_time_id(_write(tmp_path, "")) == {}

    def test_rejects_name_time_format(self, tmp_path):
        with pytest.raises(ParseError, match="TIME_ID"):
            load_time_id(_write(tmp_path, "# neuron\ttime_s\nPLML\t0.0107\n"))

    def test_rejects_non_integer_ids(self, tmp_path):
        with pytest.raises(ParseError, match="integer source indices"):
            load_time_id(_write(tmp_path, "0.001\t0.5\n"))

    def test_missing_file(self, tmp_path):
        with pytest.raises(ParseError, match="not found"):
            load_time_id(tmp_path / "nope.input_spikes")

    def test_sha256(self, tmp_path):
        p = _write(tmp_path, "0.001\t0\n")
        assert sha256_file(p) == hashlib.sha256(b"0.001\t0\n").hexdigest()


def _graph_with_sources(n=3, pop="X"):
    graph = nx.MultiDiGraph()
    graph.graph["inputs"] = [
        {"input_id": f"{pop}[{k}]", "target": f"E[{k}]", "component": "p"} for k in range(n)
    ]
    return graph


class TestAttachSpikeFiles:
    def test_attaches_times_and_returns_provenance(self, tmp_path):
        p = _write(tmp_path, "0.001\t0\n0.002\t2\n0.003\t2\n")
        graph = _graph_with_sources()
        (record,) = attach_spike_files(graph, {"X": p})
        by_id = {i["input_id"]: i for i in graph.graph["inputs"]}
        assert by_id["X[0]"]["spike_times"].tolist() == [0.001]
        assert by_id["X[1]"]["spike_times"].tolist() == []  # silent source
        assert by_id["X[2]"]["spike_times"].tolist() == [0.002, 0.003]
        assert record["sha256"] == sha256_file(p)
        assert record["format"] == "TIME_ID"
        assert record["spikes"] == 3
        assert record["sources"] == 3
        assert record["sources_with_spikes"] == 2
        assert Path(record["path"]).is_absolute()

    def test_unknown_source_index_raises(self, tmp_path):
        p = _write(tmp_path, "0.001\t7\n")
        with pytest.raises(ParseError, match="no matching input"):
            attach_spike_files(_graph_with_sources(), {"X": p})

    def test_unknown_population_raises(self, tmp_path):
        p = _write(tmp_path, "0.001\t0\n")
        with pytest.raises(ParseError, match="No inputs from spike-source population 'Y'"):
            attach_spike_files(_graph_with_sources(), {"Y": p})


class TestReferenceRun:
    def test_loads_fixture_run(self):
        run = load_reference_run(FIXTURE)
        assert run.nml.name == "Brunel2000exp_N25.net.nml"
        assert set(run.input_spike_files) == {"expoisson", "inpoisson"}
        assert run.missing_inputs == []
        assert run.instances["E_net[0]"]["v_init"] == pytest.approx(7.978291e-3)
        assert len(run.instances) == 25

    def test_build_forces_reference_timing_and_attaches_files(self):
        graph, config, instances = load_reference_run(FIXTURE).build()
        assert config.timestep == pytest.approx(2.5e-5)
        assert config.simulation_time == pytest.approx(0.02)
        assert set(config.parameters["input_spike_files"]) == {"expoisson", "inpoisson"}
        assert graph.number_of_nodes() == 25
        assert len(instances) == 25

    def test_missing_inputs_raise_unless_allowed(self, tmp_path):
        for name in ("Brunel2000exp_N25.net.nml", "LEMS_Brunel2000exp_N25.xml"):
            (tmp_path / name).write_text((FIXTURE / name).read_text())
        with pytest.raises(ParseError, match="No recorded input spikes"):
            load_reference_run(tmp_path)
        run = load_reference_run(tmp_path, allow_missing_inputs=True)
        assert sorted(run.missing_inputs) == ["expoisson", "inpoisson"]

    def test_ipoisson_alias(self, tmp_path):
        for name in ("Brunel2000exp_N25.net.nml", "LEMS_Brunel2000exp_N25.xml"):
            (tmp_path / name).write_text((FIXTURE / name).read_text())
        (tmp_path / "expoisson.txt").write_text("0.001\t0\n")
        (tmp_path / "ipoisson.txt").write_text("0.001\t0\n")
        run = load_reference_run(tmp_path)
        assert run.input_spike_files["inpoisson"].name == "ipoisson.txt"


def test_load_time_id_matches_per_source_masks(tmp_path):
    """The sort-based grouping equals the old one-mask-per-source loop."""
    rng = np.random.default_rng(1)
    times = np.round(rng.random(5000) * 0.3, 6)
    ids = rng.integers(0, 300, 5000)
    p = tmp_path / "rand.input_spikes"
    np.savetxt(p, np.column_stack([times, ids]), fmt=["%.6f", "%d"], delimiter="\t")
    data = np.loadtxt(p, ndmin=2)
    t, k = data[:, 0], data[:, 1].astype(np.int64)
    expected = {int(i): np.sort(t[k == i]) for i in np.unique(k)}
    got = load_time_id(p)
    assert list(got) == list(expected)
    for i in expected:
        np.testing.assert_array_equal(got[i], expected[i])




@pytest.mark.parametrize("chunk", [7, 64, 1 << 20])
@pytest.mark.parametrize("trailing_newline", [True, False])
def test_load_time_id_chunked_matches_whole_file(tmp_path, monkeypatch, chunk, trailing_newline):
    """Chunked two-pass loading equals a whole-file parse, wherever the
    chunk boundaries fall (mid-row included) and with or without a final newline."""
    from neuroml2loihi.inputs import spike_files

    rng = np.random.default_rng(2)
    times = np.round(rng.random(3000) * 0.3, 7)
    ids = rng.integers(0, 120, 3000)
    text = "".join(f"{float(t)!r}\t{int(k)}\n" for t, k in zip(times, ids, strict=True))
    p = _write(tmp_path, text if trailing_newline else text.rstrip("\n"))
    expected = {int(i): np.sort(times[ids == i]) for i in np.unique(ids)}
    monkeypatch.setattr(spike_files, "_CHUNK_BYTES", chunk)
    got = load_time_id(p)
    assert sorted(got) == sorted(expected)
    for i in expected:
        np.testing.assert_array_equal(got[i], expected[i])


class TestLoadTimeIdChunkedEdges:
    def test_comments_and_blank_lines(self, tmp_path):
        p = _write(tmp_path, "# header\n0.001\t3\n\n0.0005\t3\n0.002 1  # inline\n")
        got = load_time_id(p)
        assert got.keys() == {1, 3}
        assert got[3].tolist() == [0.0005, 0.001]
        assert got[1].tolist() == [0.002]

    def test_only_comments_or_blank_lines_mean_no_spikes(self, tmp_path):
        assert load_time_id(_write(tmp_path, "# nothing\n# here\n")) == {}
        assert load_time_id(_write(tmp_path, "\n\n", name="blank.input_spikes")) == {}

    @pytest.mark.parametrize(
        ("text", "match"),
        [
            ("0.1\t2\t7\n", "TIME_ID"),
            ("0.1\tx\n", "TIME_ID"),
            ("0.1\n", "TIME_ID"),
            ("0.1\t-2\n", "negative source indices"),
            ("-0.1\t2\n", "negative spike times"),
        ],
    )
    def test_malformed_rows_raise(self, tmp_path, text, match):
        with pytest.raises(ParseError, match=match):
            load_time_id(_write(tmp_path, text))


def test_quick_spike_source_scan_matches_full_parse():
    from neuroml2loihi.reference import (
        _scan_spike_source_populations,
        _spike_source_populations,
    )

    nml = FIXTURE / "Brunel2000exp_N25.net.nml"
    assert _scan_spike_source_populations(nml) == ["expoisson", "inpoisson"]
    assert _spike_source_populations(nml) == ["expoisson", "inpoisson"]


def test_quick_spike_source_scan_falls_back_on_input_lists(tmp_path):
    from neuroml2loihi.reference import _scan_spike_source_populations

    p = tmp_path / "x.net.nml"
    p.write_text(
        '<neuroml><spikeArray id="sa"/><network id="n">'
        '<population id="P" component="sa" size="1"/>'
        '<inputList id="i" population="P" component="sa"/></network></neuroml>'
    )
    assert _scan_spike_source_populations(p) is None
