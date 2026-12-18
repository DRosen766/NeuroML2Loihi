"""Tests for backend base class and concrete implementations."""

from unittest.mock import MagicMock, patch

import pytest

from neuroml2loihi.ir.config import Configuration

# Check if Lava is actually installed
try:
    import lava.magma.core.run_configs  # noqa: F401

    LAVA_INSTALLED = True
except ImportError:
    LAVA_INSTALLED = False


# Mock Lava classes for testing when Lava is not installed
class MockLoihi2SimCfg:
    """Mock Loihi2SimCfg class for testing."""

    pass


class MockLoihi2HwCfg:
    """Mock Loihi2HwCfg class for testing."""

    pass


@pytest.fixture
def mock_lava_imports():
    """Fixture to mock Lava imports for testing without Lava installed."""
    with patch.dict(
        "sys.modules",
        {
            "lava": MagicMock(),
            "lava.magma": MagicMock(),
            "lava.magma.core": MagicMock(),
            "lava.magma.core.run_configs": MagicMock(
                Loihi2SimCfg=MockLoihi2SimCfg, Loihi2HwCfg=MockLoihi2HwCfg
            ),
        },
    ):
        yield


@pytest.fixture
def backend_classes(mock_lava_imports):
    """Fixture to import backend classes with mocked Lava."""
    # Import after mocking
    from neuroml2loihi.backends import Backend, HardwareBackend, SimulatorBackend

    return Backend, HardwareBackend, SimulatorBackend


class TestBackendAbstract:
    """Tests for the abstract Backend base class."""

    def test_backend_can_be_instantiated(self, backend_classes):
        """Test that Backend can be instantiated (no abstract methods)."""
        Backend, _, _ = backend_classes
        config = Configuration()
        backend = Backend(config)
        assert isinstance(backend, Backend)


class TestBackendConstructor:
    """Tests for Backend constructor signature."""

    def test_simulator_backend_init_with_config(self, backend_classes):
        """Test SimulatorBackend can be initialized with config."""
        _, _, SimulatorBackend = backend_classes
        config = Configuration(simulation_time=10.0, timestep=0.1)
        backend = SimulatorBackend(config)

        assert backend.config is config
        assert backend.backend_params == {}

    def test_hardware_backend_init_with_config(self, backend_classes):
        """Test HardwareBackend can be initialized with config."""
        _, HardwareBackend, _ = backend_classes
        config = Configuration(simulation_time=10.0, timestep=0.1)
        backend = HardwareBackend(config)

        assert backend.config is config
        assert backend.backend_params == {}

    def test_backend_init_with_kwargs(self, backend_classes):
        """Test backend can accept additional kwargs."""
        _, _, SimulatorBackend = backend_classes
        config = Configuration()
        backend = SimulatorBackend(config, device_id=0, debug=True)

        assert backend.config is config
        assert backend.backend_params == {"device_id": 0, "debug": True}

    def test_backend_stores_config_reference(self, backend_classes):
        """Test backend stores reference to configuration."""
        _, _, SimulatorBackend = backend_classes
        config = Configuration(simulation_time=5.0)
        backend = SimulatorBackend(config)

        assert backend.config.simulation_time == 5.0


class TestBackendInterface:
    """Tests for the simplified Backend interface."""

    def test_backend_does_not_have_run_method(self, backend_classes):
        """Test that Backend does not have run() method.

        Execution is handled by Network.run(), not Backend.run().
        """
        _, _, SimulatorBackend = backend_classes
        config = Configuration()
        backend = SimulatorBackend(config)

        # Backend should NOT have a run() method
        assert not hasattr(backend, "run")

    def test_backend_does_not_have_compile_method(self, backend_classes):
        """Test that Backend does not have compile() method.

        Compilation is handled by Network, not Backend.
        """
        _, _, SimulatorBackend = backend_classes
        config = Configuration()
        backend = SimulatorBackend(config)

        # Backend should NOT have a compile() method
        assert not hasattr(backend, "compile")

    def test_backends_share_consistent_interface(self, backend_classes):
        """Test that all backend implementations share the same interface."""
        _, HardwareBackend, SimulatorBackend = backend_classes
        config = Configuration()

        sim_backend = SimulatorBackend(config)
        hw_backend = HardwareBackend(config)

        # Both should have the same public interface (just config and params)
        assert hasattr(sim_backend, "config")
        assert hasattr(hw_backend, "config")
        assert hasattr(sim_backend, "backend_params")
        assert hasattr(hw_backend, "backend_params")


class TestConcreteBackendImplementation:
    """Tests for concrete backend implementations."""

    def test_simulator_backend_is_backend_subclass(self, backend_classes):
        """Test SimulatorBackend inherits from Backend."""
        Backend, _, SimulatorBackend = backend_classes
        assert issubclass(SimulatorBackend, Backend)

    def test_hardware_backend_is_backend_subclass(self, backend_classes):
        """Test HardwareBackend inherits from Backend."""
        Backend, HardwareBackend, _ = backend_classes
        assert issubclass(HardwareBackend, Backend)

    def test_simulator_backend_can_be_instantiated(self, backend_classes):
        """Test SimulatorBackend can be created."""
        Backend, _, SimulatorBackend = backend_classes
        config = Configuration()
        backend = SimulatorBackend(config)
        assert isinstance(backend, SimulatorBackend)
        assert isinstance(backend, Backend)

    def test_hardware_backend_can_be_instantiated(self, backend_classes):
        """Test HardwareBackend can be created."""
        Backend, HardwareBackend, _ = backend_classes
        config = Configuration()
        backend = HardwareBackend(config)
        assert isinstance(backend, HardwareBackend)
        assert isinstance(backend, Backend)


class TestLavaBackendProperty:
    """Tests for Lava backend property integration."""

    def test_backend_property_exists(self, backend_classes):
        """Test that all backends expose a backend property."""
        _, HardwareBackend, SimulatorBackend = backend_classes
        config = Configuration()

        sim = SimulatorBackend(config)
        hw = HardwareBackend(config)

        assert hasattr(sim, "backend")
        assert hasattr(hw, "backend")

    def test_backend_property_returns_backend_classes(self, backend_classes):
        """Test backend property returns backend configuration classes."""
        _, HardwareBackend, SimulatorBackend = backend_classes
        config = Configuration()

        sim = SimulatorBackend(config)
        hw = HardwareBackend(config)

        # Should return backend classes (not None)
        assert sim.backend is not None
        assert hw.backend is not None

        # Should be classes (types)
        assert isinstance(sim.backend, type)
        assert isinstance(hw.backend, type)


@pytest.mark.skipif(not LAVA_INSTALLED, reason="Lava required for integration tests")
class TestLavaBackendPropertyWithRealLava:
    """Integration tests with actual Lava installation."""

    def test_backend_property_returns_actual_lava_classes(self):
        """Test backend property returns actual Lava backend classes when Lava is installed."""
        from lava.magma.core.run_configs import Loihi2HwCfg, Loihi2SimCfg

        from neuroml2loihi.backends import HardwareBackend, SimulatorBackend

        config = Configuration()

        sim = SimulatorBackend(config)
        hw = HardwareBackend(config)

        # Should return the actual Lava backend classes
        assert sim.backend is Loihi2SimCfg
        # N2LLoihi2HwCfg: Loihi2HwCfg plus N2L's hardware process models.
        assert issubclass(hw.backend, Loihi2HwCfg)
