"""Tests for Configuration IR component."""

import pytest

from neuroml2loihi.ir import Configuration


class TestConfiguration:
    """Test suite for Configuration class."""

    def test_config_init_empty(self):
        """Test configuration initialization without arguments."""
        config = Configuration()
        assert config is not None
        assert config.simulation_time is None
        assert config.timestep is None
        assert config.parameters == {}

    def test_config_init_with_args(self):
        """Test configuration initialization with arguments."""
        config = Configuration(simulation_time=1.0, timestep=0.001)
        assert config.simulation_time == 1.0
        assert config.timestep == 0.001

    def test_set_parameter(self):
        """Test setting a configuration parameter."""
        config = Configuration()
        config.set_parameter("learning_rate", 0.01)
        assert config.parameters["learning_rate"] == 0.01

    def test_get_parameter(self):
        """Test getting a configuration parameter."""
        config = Configuration()
        config.set_parameter("batch_size", 32)

        assert config.get_parameter("batch_size") == 32
        assert config.get_parameter("nonexistent") is None
        assert config.get_parameter("nonexistent", default=10) == 10

    def test_to_dict(self):
        """Test converting configuration to dictionary."""
        config = Configuration(simulation_time=2.0, timestep=0.0001)
        config.set_parameter("custom_param", "value")

        data = config.to_dict()
        assert data["simulation_time"] == 2.0
        assert data["timestep"] == 0.0001
        assert data["parameters"]["custom_param"] == "value"

    def test_from_dict(self):
        """Test creating configuration from dictionary."""
        data = {
            "simulation_time": 1.5,
            "timestep": 0.0005,
            "parameters": {"key1": "val1", "key2": 100},
        }

        config = Configuration.from_dict(data)
        assert config.simulation_time == 1.5
        assert config.timestep == 0.0005
        assert config.parameters["key1"] == "val1"
        assert config.parameters["key2"] == 100

    def test_from_dict_minimal(self):
        """Test creating configuration from minimal dictionary."""
        data = {}
        config = Configuration.from_dict(data)

        assert config.simulation_time is None
        assert config.timestep is None
        assert config.parameters == {}

    def test_validate_valid_config(self):
        """Test validation passes for valid configuration."""
        config = Configuration(simulation_time=1.0, timestep=0.001)
        # validate() returns None and leaves fields intact for a valid config
        assert config.validate() is None
        assert config.simulation_time == 1.0
        assert config.timestep == 0.001

    def test_validate_negative_simulation_time(self):
        """Test validation fails for negative simulation time."""
        config = Configuration(simulation_time=-1.0)
        with pytest.raises(ValueError, match="simulation_time must be positive"):
            config.validate()

    def test_validate_zero_simulation_time(self):
        """Test validation fails for zero simulation time."""
        config = Configuration(simulation_time=0.0)
        with pytest.raises(ValueError, match="simulation_time must be positive"):
            config.validate()

    def test_validate_negative_timestep(self):
        """Test validation fails for negative timestep."""
        config = Configuration(timestep=-0.001)
        with pytest.raises(ValueError, match="timestep must be positive"):
            config.validate()

    def test_validate_zero_timestep(self):
        """Test validation fails for zero timestep."""
        config = Configuration(timestep=0.0)
        with pytest.raises(ValueError, match="timestep must be positive"):
            config.validate()

    def test_validate_timestep_larger_than_simulation_time(self):
        """Test validation fails when timestep > simulation_time."""
        config = Configuration(simulation_time=0.001, timestep=0.01)
        with pytest.raises(
            ValueError, match="timestep .* cannot be larger than simulation_time"
        ):
            config.validate()

    def test_num_steps_basic(self):
        """num_steps == round(simulation_time / timestep)."""
        assert Configuration(simulation_time=1.0, timestep=0.1).num_steps == 10

    def test_num_steps_handles_float_rounding(self):
        """Regression: 0.300s @ 0.02ms step must give 15000, not 14999.

        Naive ``int(0.300 / 0.00002) == 14999``.
        """
        config = Configuration(simulation_time=0.300, timestep=0.00002)
        assert config.num_steps == 15000

    def test_num_steps_requires_both_fields(self):
        """num_steps raises if simulation_time or timestep is unset."""
        with pytest.raises(ValueError, match="num_steps"):
            _ = Configuration(simulation_time=1.0).num_steps
        with pytest.raises(ValueError, match="num_steps"):
            _ = Configuration(timestep=0.001).num_steps

    def test_validate_none_values(self):
        """Test validation passes when values are None."""
        config = Configuration()
        # validate() returns None when all optional fields are unset
        assert config.validate() is None
        assert config.simulation_time is None
        assert config.timestep is None

    def test_roundtrip_serialization(self):
        """Test that to_dict/from_dict round-trip preserves data."""
        original = Configuration(simulation_time=3.0, timestep=0.0002)
        original.set_parameter("p1", 1)
        original.set_parameter("p2", "test")

        data = original.to_dict()
        restored = Configuration.from_dict(data)

        assert restored.simulation_time == original.simulation_time
        assert restored.timestep == original.timestep
        assert restored.parameters == original.parameters

    def test_from_dict_invalid_parameters_type(self):
        """Test from_dict raises TypeError for non-dict parameters."""
        data = {
            "simulation_time": 1.0,
            "parameters": "not a dict",  # Invalid type
        }

        with pytest.raises(TypeError, match="parameters must be a dictionary"):
            Configuration.from_dict(data)

    def test_validate_output_neurons_not_list(self):
        """Test validation fails when output_neurons is not a list."""
        config = Configuration(simulation_time=1.0, timestep=0.001)
        config.output_neurons = "not a list"  # Invalid type
        with pytest.raises(TypeError, match="output_neurons must be a list"):
            config.validate()

    def test_validate_output_neurons_contains_non_string(self):
        """Test validation fails when output_neurons contains non-strings."""
        config = Configuration(
            simulation_time=1.0,
            timestep=0.001,
            output_neurons=["neuron_A", 123, "neuron_B"],  # Contains int
        )
        with pytest.raises(TypeError, match="output_neurons must contain only strings"):
            config.validate()

    def test_validate_output_file_invalid_type(self):
        """Test validation fails when output_file is not str or None."""
        config = Configuration(simulation_time=1.0, timestep=0.001)
        config.output_file = 123  # Invalid type
        with pytest.raises(TypeError, match="output_file must be str or None"):
            config.validate()

    def test_validate_output_neurons_empty_list(self):
        """Test validation passes with empty output_neurons list."""
        config = Configuration(simulation_time=1.0, timestep=0.001, output_neurons=[])
        # validate() returns None and preserves the empty output_neurons list
        assert config.validate() is None
        assert config.output_neurons == []

    def test_validate_output_neurons_valid_list(self):
        """Test validation passes with valid output_neurons list."""
        config = Configuration(
            simulation_time=1.0,
            timestep=0.001,
            output_neurons=["neuron_A[0]", "neuron_B[1]"],
        )
        # validate() returns None and preserves the output_neurons list
        assert config.validate() is None
        assert config.output_neurons == ["neuron_A[0]", "neuron_B[1]"]

    def test_validate_output_file_none(self):
        """Test validation passes when output_file is None."""
        config = Configuration(simulation_time=1.0, timestep=0.001, output_file=None)
        # validate() returns None and leaves output_file as None
        assert config.validate() is None
        assert config.output_file is None

    def test_validate_output_file_valid_string(self):
        """Test validation passes when output_file is a valid string."""
        config = Configuration(
            simulation_time=1.0, timestep=0.001, output_file="output.dat"
        )
        # validate() returns None and preserves the output_file string
        assert config.validate() is None
        assert config.output_file == "output.dat"

    def test_roundtrip_with_output_neurons_and_file(self):
        """Test to_dict/from_dict round-trip preserves output data."""
        original = Configuration(
            simulation_time=1.0,
            timestep=0.001,
            output_neurons=["neuron_A[0]", "neuron_B[1]"],
            output_file="voltages.dat",
        )
        original.set_parameter("seed", 42)

        data = original.to_dict()
        restored = Configuration.from_dict(data)

        assert restored.simulation_time == original.simulation_time
        assert restored.timestep == original.timestep
        assert restored.output_neurons == original.output_neurons
        assert restored.output_file == original.output_file
        assert restored.parameters == original.parameters

    def test_roundtrip_with_output_neurons(self):
        """Test to_dict/from_dict round-trip preserves output data."""
        original = Configuration(
            simulation_time=1.0,
            timestep=0.001,
            output_neurons=["neuron_A[0]", "neuron_B[1]"],
            output_file="voltages.dat",
        )
        original.set_parameter("seed", 42)

        data = original.to_dict()
        restored = Configuration.from_dict(data)

        assert restored.simulation_time == original.simulation_time
        assert restored.timestep == original.timestep
        assert restored.output_neurons == original.output_neurons
        assert restored.output_file == original.output_file
        assert restored.parameters == original.parameters


class TestGetFlag:
    @pytest.mark.parametrize(
        ("value", "expected"),
        [(True, True), (False, False), ("true", True), (" Off ", False), ("1", True), (0, False)],
    )
    def test_accepts_bools_and_boolean_strings(self, value, expected):
        config = Configuration()
        config.set_parameter("record_voltage", value)
        assert config.get_flag("record_voltage", True) is expected

    def test_default_when_absent(self):
        assert Configuration().get_flag("record_voltage", True) is True

    def test_rejects_other_values(self):
        config = Configuration()
        config.set_parameter("record_voltage", "sometimes")
        with pytest.raises(ValueError, match="record_voltage"):
            config.get_flag("record_voltage", True)
