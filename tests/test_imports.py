"""Basic import tests to verify package structure and modules load successfully."""


def test_import_main_package():
    """Test that the main package imports successfully."""
    import neuroml2loihi

    assert hasattr(neuroml2loihi, "__version__")


def test_import_exceptions():
    """Test that exception classes can be imported."""
    from neuroml2loihi.exceptions import (
        ArtifactError,
        CompileError,
        NeuroML2LoihiError,
        ParseError,
        RunError,
    )

    # Verify they are proper exception classes
    assert issubclass(ParseError, NeuroML2LoihiError)
    assert issubclass(CompileError, NeuroML2LoihiError)
    assert issubclass(RunError, NeuroML2LoihiError)
    assert issubclass(ArtifactError, NeuroML2LoihiError)


def test_import_parsers():
    """Test that parser modules import successfully."""
    from neuroml2loihi.parsers import LEMSParser, NMLParser, Parser

    # Verify classes are available
    assert Parser is not None
    assert NMLParser is not None
    assert LEMSParser is not None


def test_import_ir():
    """Test that IR modules import successfully."""
    from neuroml2loihi.ir import Configuration

    # Verify class is available
    assert Configuration is not None


def test_import_networks():
    """Test that network module imports successfully."""
    from neuroml2loihi.networks import Network

    # Verify class is available
    assert Network is not None


def test_import_backends():
    """Test that backend modules import successfully.

    Note: This test will be skipped if Lava is not installed,
    as backends now require Lava to be available.
    """
    pytest = __import__("pytest")
    try:
        from neuroml2loihi.backends import Backend, HardwareBackend, SimulatorBackend

        # Verify classes are available
        assert Backend is not None
        assert SimulatorBackend is not None
        assert HardwareBackend is not None
    except ImportError as e:
        if "lava" in str(e).lower():
            pytest.skip("Lava not installed - backends require Lava")
        else:
            raise


def test_import_analysis():
    """Test that analysis module imports successfully."""
    from neuroml2loihi.analysis import Plotter

    # Verify class is available
    assert Plotter is not None


def test_import_comparison():
    """Test that comparison module imports successfully."""
    from neuroml2loihi.comparison import Comparison

    # Verify class is available
    assert Comparison is not None


def test_import_experiments():
    """Test that experiments module imports successfully."""
    from neuroml2loihi.experiments import Experiment

    # Verify class is available
    assert Experiment is not None


def test_import_mappings():
    """Test that mappings module imports successfully."""
    from neuroml2loihi.mappings import NEUROPROCMAPPING

    # Verify the mapping is available and behaves like a dict
    assert NEUROPROCMAPPING is not None
    # Check it has dict-like methods
    assert hasattr(NEUROPROCMAPPING, "keys")
    assert hasattr(NEUROPROCMAPPING, "values")
    assert hasattr(NEUROPROCMAPPING, "items")


def test_exception_hierarchy():
    """Test that custom exceptions have correct hierarchy."""
    from neuroml2loihi.exceptions import (
        ArtifactError,
        CompileError,
        NeuroML2LoihiError,
        ParseError,
        RunError,
    )

    # All custom exceptions should inherit from base exception
    assert issubclass(NeuroML2LoihiError, Exception)
    assert issubclass(ParseError, Exception)
    assert issubclass(CompileError, Exception)
    assert issubclass(RunError, Exception)
    assert issubclass(ArtifactError, Exception)


def test_instantiate_basic_classes():
    """Test that basic classes can be instantiated."""
    from neuroml2loihi.ir import Configuration

    # Configuration should instantiate without arguments
    config = Configuration()
    assert config is not None
    assert hasattr(config, "parameters")
