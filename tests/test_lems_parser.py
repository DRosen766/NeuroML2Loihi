"""Tests for LEMSParser implementation."""

import tempfile
from pathlib import Path

import pytest

from neuroml2loihi.exceptions import ParseError
from neuroml2loihi.ir.config import Configuration, OutputFileSpec
from neuroml2loihi.parsers.lems import LEMSParser


class TestLEMSParserBasic:
    """Test basic LEMSParser functionality."""

    def test_lemsparser_can_be_instantiated(self):
        """Test that LEMSParser can be instantiated with valid file."""
        fixture_path = (
            Path(__file__).parent / "fixtures" / "minimal_experiment.lems.xml"
        )
        parser = LEMSParser(fixture_path)
        assert parser.file_path == fixture_path

    def test_lemsparser_raises_on_nonexistent_file(self):
        """Test that LEMSParser raises FileNotFoundError for missing file."""
        with pytest.raises(FileNotFoundError):
            LEMSParser("/tmp/nonexistent_file.xml")

    def test_parse_returns_configuration(self):
        """Test that parse() returns a Configuration object."""
        fixture_path = (
            Path(__file__).parent / "fixtures" / "minimal_experiment.lems.xml"
        )
        parser = LEMSParser(fixture_path)
        config = parser.parse()
        assert isinstance(config, Configuration)

    def test_parse_invalid_xml_raises_parse_error(self):
        """Test that invalid XML raises ParseError."""
        with tempfile.NamedTemporaryFile(mode="w", suffix=".xml", delete=False) as f:
            f.write("<invalid><xml>")
            temp_file = f.name

        try:
            parser = LEMSParser(temp_file)
            with pytest.raises(ParseError, match="Failed to parse XML"):
                parser.parse()
        finally:
            Path(temp_file).unlink()

    def test_parse_non_lems_root_raises_error(self):
        """Test that non-Lems root element raises ParseError."""
        xml_content = """<?xml version="1.0"?>
        <NotLems>
            <Simulation id="test" length="100ms" step="0.1ms"/>
        </NotLems>
        """
        with tempfile.NamedTemporaryFile(mode="w", suffix=".xml", delete=False) as f:
            f.write(xml_content)
            temp_file = f.name

        try:
            parser = LEMSParser(temp_file)
            with pytest.raises(ParseError, match="Root element must be 'Lems'"):
                parser.parse()
        finally:
            Path(temp_file).unlink()

    def test_parse_missing_simulation_raises_error(self):
        """Test that missing Simulation element raises ParseError."""
        xml_content = """<?xml version="1.0"?>
        <Lems>
            <Target component="test"/>
        </Lems>
        """
        with tempfile.NamedTemporaryFile(mode="w", suffix=".xml", delete=False) as f:
            f.write(xml_content)
            temp_file = f.name

        try:
            parser = LEMSParser(temp_file)
            with pytest.raises(ParseError, match="No Simulation element found"):
                parser.parse()
        finally:
            Path(temp_file).unlink()


class TestLEMSParserSimulationParameters:
    """Test parsing of simulation parameters."""

    def test_parse_simulation_time(self):
        """Test that simulation time is parsed correctly."""
        fixture_path = (
            Path(__file__).parent / "fixtures" / "minimal_experiment.lems.xml"
        )
        parser = LEMSParser(fixture_path)
        config = parser.parse()

        # minimal_experiment.lems.xml has length="100ms"
        assert config.simulation_time == 0.1  # 100ms = 0.1s

    def test_parse_timestep(self):
        """Test that timestep is parsed correctly."""
        fixture_path = (
            Path(__file__).parent / "fixtures" / "minimal_experiment.lems.xml"
        )
        parser = LEMSParser(fixture_path)
        config = parser.parse()

        # minimal_experiment.lems.xml has step="0.1ms"
        assert config.timestep == 0.0001  # 0.1ms = 0.0001s

    def test_parse_seed(self):
        """Test that seed parameter is parsed correctly."""
        fixture_path = (
            Path(__file__).parent / "fixtures" / "minimal_experiment.lems.xml"
        )
        parser = LEMSParser(fixture_path)
        config = parser.parse()

        # minimal_experiment.lems.xml has seed="42"
        assert config.get_parameter("seed") == 42

    def test_parse_simulation_id(self):
        """Test that simulation ID is stored as parameter."""
        fixture_path = (
            Path(__file__).parent / "fixtures" / "minimal_experiment.lems.xml"
        )
        parser = LEMSParser(fixture_path)
        config = parser.parse()

        assert config.get_parameter("simulation_id") == "Sim_minimal_test"

    def test_parse_target(self):
        """Test that target is stored as parameter."""
        fixture_path = (
            Path(__file__).parent / "fixtures" / "minimal_experiment.lems.xml"
        )
        parser = LEMSParser(fixture_path)
        config = parser.parse()

        assert config.get_parameter("target") == "minimal_test_network"

    def test_parse_input_duration_override(self):
        """inputDuration on <Simulation> is parsed into input_duration_seconds."""
        xml_content = """<?xml version="1.0"?>
        <Lems>
            <Simulation id="test" length="900ms" step="0.1ms" inputDuration="750ms"/>
        </Lems>
        """
        with tempfile.NamedTemporaryFile(mode="w", suffix=".xml", delete=False) as f:
            f.write(xml_content)
            temp_file = f.name

        try:
            config = LEMSParser(temp_file).parse()
            assert config.get_parameter("input_duration_seconds") == pytest.approx(0.75)
        finally:
            Path(temp_file).unlink()

    def test_input_duration_absent_leaves_parameter_unset(self):
        """No inputDuration attribute means input_duration_seconds is not set."""
        xml_content = """<?xml version="1.0"?>
        <Lems>
            <Simulation id="test" length="900ms" step="0.1ms"/>
        </Lems>
        """
        with tempfile.NamedTemporaryFile(mode="w", suffix=".xml", delete=False) as f:
            f.write(xml_content)
            temp_file = f.name

        try:
            config = LEMSParser(temp_file).parse()
            assert config.get_parameter("input_duration_seconds") is None
        finally:
            Path(temp_file).unlink()

    def test_invalid_input_duration_is_ignored(self):
        """A malformed inputDuration is warned-and-ignored, not fatal."""
        xml_content = """<?xml version="1.0"?>
        <Lems>
            <Simulation id="test" length="900ms" step="0.1ms" inputDuration="notatime"/>
        </Lems>
        """
        with tempfile.NamedTemporaryFile(mode="w", suffix=".xml", delete=False) as f:
            f.write(xml_content)
            temp_file = f.name

        try:
            config = LEMSParser(temp_file).parse()
            assert config.get_parameter("input_duration_seconds") is None
        finally:
            Path(temp_file).unlink()

    def test_simulation_missing_id_raises_error(self):
        """Test that Simulation without id raises ParseError."""
        xml_content = """<?xml version="1.0"?>
        <Lems>
            <Simulation length="100ms" step="0.1ms"/>
        </Lems>
        """
        with tempfile.NamedTemporaryFile(mode="w", suffix=".xml", delete=False) as f:
            f.write(xml_content)
            temp_file = f.name

        try:
            parser = LEMSParser(temp_file)
            with pytest.raises(ParseError, match="missing 'id' attribute"):
                parser.parse()
        finally:
            Path(temp_file).unlink()

    def test_simulation_missing_length_raises_error(self):
        """Test that Simulation without length raises ParseError."""
        xml_content = """<?xml version="1.0"?>
        <Lems>
            <Simulation id="test" step="0.1ms"/>
        </Lems>
        """
        with tempfile.NamedTemporaryFile(mode="w", suffix=".xml", delete=False) as f:
            f.write(xml_content)
            temp_file = f.name

        try:
            parser = LEMSParser(temp_file)
            with pytest.raises(ParseError, match="missing 'length' attribute"):
                parser.parse()
        finally:
            Path(temp_file).unlink()

    def test_simulation_missing_step_raises_error(self):
        """Test that Simulation without step raises ParseError."""
        xml_content = """<?xml version="1.0"?>
        <Lems>
            <Simulation id="test" length="100ms"/>
        </Lems>
        """
        with tempfile.NamedTemporaryFile(mode="w", suffix=".xml", delete=False) as f:
            f.write(xml_content)
            temp_file = f.name

        try:
            parser = LEMSParser(temp_file)
            with pytest.raises(ParseError, match="missing 'step' attribute"):
                parser.parse()
        finally:
            Path(temp_file).unlink()


class TestLEMSParserTimeValues:
    """Test parsing of time value strings."""

    def test_parse_milliseconds(self):
        """Test parsing millisecond time values."""
        xml_content = """<?xml version="1.0"?>
        <Lems>
            <Simulation id="test" length="500ms" step="0.5ms"/>
        </Lems>
        """
        with tempfile.NamedTemporaryFile(mode="w", suffix=".xml", delete=False) as f:
            f.write(xml_content)
            temp_file = f.name

        try:
            parser = LEMSParser(temp_file)
            config = parser.parse()
            assert config.simulation_time == 0.5  # 500ms
            assert config.timestep == 0.0005  # 0.5ms
        finally:
            Path(temp_file).unlink()

    def test_parse_seconds(self):
        """Test parsing second time values."""
        xml_content = """<?xml version="1.0"?>
        <Lems>
            <Simulation id="test" length="2s" step="0.001s"/>
        </Lems>
        """
        with tempfile.NamedTemporaryFile(mode="w", suffix=".xml", delete=False) as f:
            f.write(xml_content)
            temp_file = f.name

        try:
            parser = LEMSParser(temp_file)
            config = parser.parse()
            assert config.simulation_time == 2.0
            assert config.timestep == 0.001
        finally:
            Path(temp_file).unlink()

    def test_parse_time_with_spaces(self):
        """Test parsing time values with spaces."""
        xml_content = """<?xml version="1.0"?>
        <Lems>
            <Simulation id="test" length="100 ms" step="0.1 ms"/>
        </Lems>
        """
        with tempfile.NamedTemporaryFile(mode="w", suffix=".xml", delete=False) as f:
            f.write(xml_content)
            temp_file = f.name

        try:
            parser = LEMSParser(temp_file)
            config = parser.parse()
            assert config.simulation_time == 0.1
            assert config.timestep == 0.0001
        finally:
            Path(temp_file).unlink()

    def test_parse_unitless_time_treated_as_seconds(self):
        """Test that unitless time values are treated as seconds."""
        xml_content = """<?xml version="1.0"?>
        <Lems>
            <Simulation id="test" length="1.5" step="0.001"/>
        </Lems>
        """
        with tempfile.NamedTemporaryFile(mode="w", suffix=".xml", delete=False) as f:
            f.write(xml_content)
            temp_file = f.name

        try:
            parser = LEMSParser(temp_file)
            config = parser.parse()
            assert config.simulation_time == 1.5
            assert config.timestep == 0.001
        finally:
            Path(temp_file).unlink()

    def test_invalid_time_format_raises_error(self):
        """Test that invalid time format raises ParseError."""
        xml_content = """<?xml version="1.0"?>
        <Lems>
            <Simulation id="test" length="invalid" step="0.1ms"/>
        </Lems>
        """
        with tempfile.NamedTemporaryFile(mode="w", suffix=".xml", delete=False) as f:
            f.write(xml_content)
            temp_file = f.name

        try:
            parser = LEMSParser(temp_file)
            with pytest.raises(ParseError, match="Invalid time value format"):
                parser.parse()
        finally:
            Path(temp_file).unlink()

    def test_unsupported_time_unit_raises_error(self):
        """Test that unsupported time unit raises ParseError."""
        xml_content = """<?xml version="1.0"?>
        <Lems>
            <Simulation id="test" length="100hours" step="0.1ms"/>
        </Lems>
        """
        with tempfile.NamedTemporaryFile(mode="w", suffix=".xml", delete=False) as f:
            f.write(xml_content)
            temp_file = f.name

        try:
            parser = LEMSParser(temp_file)
            with pytest.raises(ParseError, match="Unsupported time unit"):
                parser.parse()
        finally:
            Path(temp_file).unlink()


class TestLEMSParserRecordings:
    """Test parsing of recording specifications."""

    def test_parse_output_file_recordings(self):
        """Test that OutputFile recordings are parsed correctly."""
        fixture_path = (
            Path(__file__).parent / "fixtures" / "minimal_experiment.lems.xml"
        )
        parser = LEMSParser(fixture_path)
        config = parser.parse()

        # Check that neuron names were extracted
        assert len(config.output_neurons) >= 2  # At least 2 OutputColumns in fixture

        # Check for specific neurons from fixture
        assert (
            "test_neuron_cell" in config.output_neurons
            or "neuron_A" in config.output_neurons
        )

    def test_recording_has_output_file(self):
        """Test that recordings from OutputFile have output_file field."""
        fixture_path = (
            Path(__file__).parent / "fixtures" / "minimal_experiment.lems.xml"
        )
        parser = LEMSParser(fixture_path)
        config = parser.parse()

        # Check that output file was set
        assert config.output_file is not None
        assert config.output_file == "test.v.dat"

    def test_parse_display_recordings(self):
        """Test that Display recordings are ignored."""
        fixture_path = (
            Path(__file__).parent / "fixtures" / "minimal_experiment.lems.xml"
        )
        parser = LEMSParser(fixture_path)
        config = parser.parse()

        # Display elements should be ignored, only OutputFile matters
        assert config.output_file == "test.v.dat"

    def test_empty_simulation_has_no_recordings(self):
        """Test that simulation without recordings has empty list."""
        xml_content = """<?xml version="1.0"?>
        <Lems>
            <Simulation id="test" length="100ms" step="0.1ms"/>
        </Lems>
        """
        with tempfile.NamedTemporaryFile(mode="w", suffix=".xml", delete=False) as f:
            f.write(xml_content)
            temp_file = f.name

        try:
            parser = LEMSParser(temp_file)
            config = parser.parse()
            assert len(config.output_neurons) == 0
            assert config.output_file is None
        finally:
            Path(temp_file).unlink()

    def test_multiple_output_files(self):
        """Multiple OutputFile elements are kept as separate specs."""
        xml_content = """<?xml version="1.0"?>
        <Lems>
            <Simulation id="test" length="100ms" step="0.1ms">
                <OutputFile id="voltages" fileName="voltages.dat">
                    <OutputColumn id="popA_v" quantity="popA/0/cell/v"/>
                </OutputFile>
                <OutputFile id="spikes" fileName="spikes.dat">
                    <OutputColumn id="popB_v" quantity="popB/0/cell/v"/>
                </OutputFile>
            </Simulation>
        </Lems>
        """
        with tempfile.NamedTemporaryFile(mode="w", suffix=".xml", delete=False) as f:
            f.write(xml_content)
            temp_file = f.name

        try:
            parser = LEMSParser(temp_file)
            config = parser.parse()

            assert len(config.output_files) == 2
            ids = [s.id for s in config.output_files]
            assert ids == ["voltages", "spikes"]
            assert config.output_files[0].file_name == "voltages.dat"
            assert config.output_files[1].file_name == "spikes.dat"

            spike_spec = config.spike_output_file()
            assert spike_spec is not None
            assert spike_spec.neuron_names() == ["popB"]

            voltage_specs = config.voltage_output_files()
            assert len(voltage_specs) == 1
            assert voltage_specs[0].neuron_names() == ["popA"]

            # Deprecated derived fields: union of all column neurons.
            assert set(config.output_neurons) == {"popA", "popB"}
            # Deprecated output_file mirrors the first OutputFile.
            assert config.output_file == "voltages.dat"
        finally:
            Path(temp_file).unlink()


class TestLEMSParserOutputFiles:
    """Tests for the canonical OutputFileSpec recording structure."""

    def _parse_xml(self, xml_content: str) -> Configuration:
        with tempfile.NamedTemporaryFile(mode="w", suffix=".xml", delete=False) as f:
            f.write(xml_content)
            temp_file = f.name
        try:
            return LEMSParser(temp_file).parse()
        finally:
            Path(temp_file).unlink()

    def test_spike_output_file_resolved_by_id(self):
        """The OutputFile with id=='spikes' is selected as the spike spec."""
        config = self._parse_xml(
            """<?xml version="1.0"?>
            <Lems>
                <Simulation id="t" length="100ms" step="0.1ms">
                    <OutputFile id="neurons_v" fileName="v.dat">
                        <OutputColumn id="A_v" quantity="A/0/cell/v"/>
                        <OutputColumn id="B_v" quantity="B/0/cell/v"/>
                    </OutputFile>
                    <OutputFile id="spikes" fileName="spk.dat">
                        <OutputColumn id="A_v" quantity="A/0/cell/v"/>
                    </OutputFile>
                </Simulation>
            </Lems>
            """
        )

        spike_spec = config.spike_output_file()
        assert spike_spec is not None
        assert spike_spec.file_name == "spk.dat"
        assert spike_spec.neuron_names() == ["A"]

        voltage_specs = config.voltage_output_files()
        assert len(voltage_specs) == 1
        assert voltage_specs[0].file_name == "v.dat"
        assert voltage_specs[0].neuron_names() == ["A", "B"]

    def test_no_spike_output_file(self):
        """Absent <OutputFile id='spikes'> → spike_output_file() is None."""
        config = self._parse_xml(
            """<?xml version="1.0"?>
            <Lems>
                <Simulation id="t" length="100ms" step="0.1ms">
                    <OutputFile id="neurons_v" fileName="v.dat">
                        <OutputColumn id="A_v" quantity="A/0/cell/v"/>
                    </OutputFile>
                </Simulation>
            </Lems>
            """
        )
        assert config.spike_output_file() is None
        assert len(config.voltage_output_files()) == 1

    def test_output_file_neuron_names_dedup(self):
        """neuron_names() dedups while preserving column order."""
        spec = OutputFileSpec(
            id="x",
            file_name="x.dat",
            columns=[
                {"id": "A_v", "quantity": "A/0/cell/v"},
                {"id": "A_i", "quantity": "A/0/cell/i"},
                {"id": "B_v", "quantity": "B/0/cell/v"},
            ],
        )
        assert spec.neuron_names() == ["A", "B"]

    def test_output_files_round_trip_serialization(self):
        """Configuration.from_dict(to_dict) preserves output_files."""
        config = self._parse_xml(
            """<?xml version="1.0"?>
            <Lems>
                <Simulation id="t" length="100ms" step="0.1ms">
                    <OutputFile id="neurons_v" fileName="v.dat">
                        <OutputColumn id="A_v" quantity="A/0/cell/v"/>
                    </OutputFile>
                    <OutputFile id="spikes" fileName="spk.dat">
                        <OutputColumn id="A_v" quantity="A/0/cell/v"/>
                    </OutputFile>
                </Simulation>
            </Lems>
            """
        )

        restored = Configuration.from_dict(config.to_dict())
        assert [s.id for s in restored.output_files] == ["neurons_v", "spikes"]
        assert restored.spike_output_file().file_name == "spk.dat"
        assert restored.voltage_output_files()[0].file_name == "v.dat"


class TestLEMSParserIntegration:
    """Integration tests for complete LEMS parsing."""

    def test_parse_complete_minimal_experiment(self):
        """Test parsing a complete minimal LEMS experiment."""
        fixture_path = (
            Path(__file__).parent / "fixtures" / "minimal_experiment.lems.xml"
        )
        parser = LEMSParser(fixture_path)
        config = parser.parse()

        # Verify configuration is valid
        config.validate()

        # Verify simulation parameters
        assert config.simulation_time == 0.1  # 100ms
        assert config.timestep == 0.0001  # 0.1ms

        # Verify recordings exist
        assert len(config.output_neurons) >= 2
        assert config.output_file == "test.v.dat"

        # Verify parameters
        assert config.get_parameter("simulation_id") == "Sim_minimal_test"
        assert config.get_parameter("target") == "minimal_test_network"
        assert config.get_parameter("seed") == 42

    def test_configuration_serialization(self):
        """Test that parsed configuration can be serialized and deserialized."""
        fixture_path = (
            Path(__file__).parent / "fixtures" / "minimal_experiment.lems.xml"
        )
        parser = LEMSParser(fixture_path)
        config = parser.parse()

        # Serialize to dict
        config_dict = config.to_dict()

        # Verify dict structure
        assert "simulation_time" in config_dict
        assert "timestep" in config_dict
        assert "parameters" in config_dict
        assert "output_neurons" in config_dict
        assert "output_file" in config_dict

        # Deserialize and compare
        restored = Configuration.from_dict(config_dict)
        assert restored.simulation_time == config.simulation_time
        assert restored.timestep == config.timestep
        assert len(restored.output_neurons) == len(config.output_neurons)
        assert restored.output_file == config.output_file

    def test_parse_and_validate(self):
        """Test that parsed configuration passes validation."""
        fixture_path = (
            Path(__file__).parent / "fixtures" / "minimal_experiment.lems.xml"
        )
        parser = LEMSParser(fixture_path)
        config = parser.parse()

        # validate() returns None and the parsed config carries the fixture values
        assert config.validate() is None
        assert config.simulation_time == 0.1
        assert config.timestep == 0.0001
        assert config.output_file == "test.v.dat"

    def test_invalid_configuration_fails_validation(self):
        """Test that invalid configuration fails validation."""
        xml_content = """<?xml version="1.0"?>
        <Lems>
            <Simulation id="test" length="0.001ms" step="1ms"/>
        </Lems>
        """
        with tempfile.NamedTemporaryFile(mode="w", suffix=".xml", delete=False) as f:
            f.write(xml_content)
            temp_file = f.name

        try:
            parser = LEMSParser(temp_file)
            config = parser.parse()

            # timestep > simulation_time, should fail validation
            with pytest.raises(ValueError, match="cannot be larger than"):
                config.validate()
        finally:
            Path(temp_file).unlink()
