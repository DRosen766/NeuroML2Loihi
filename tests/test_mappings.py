"""Tests for the Mapping module."""

import pytest

# Try to import the mappings module, skip all tests if Lava is not installed
pytest.importorskip(
    "lava.proc.lif.process",
    reason="Lava is required for mappings tests but must be installed from source",
)

from neuroml2loihi.mappings import (
    NEUROPROCMAPPING,
    get_mapping,
    get_params_for_tag,
    get_process_for_tag,
    is_hardware_capable,
    list_available_tags,
    register_mapping,
)

#: Built-in input components (no Lava process of their own).
INPUT_TAGS = {"pulseGenerator", "spikeArray", "SpikeSourcePoisson"}


class TestNEUROPROCMAPPING:
    """Test suite for NEUROPROCMAPPING dictionary."""

    def test_neuroprocmapping_is_dict(self):
        """Test that NEUROPROCMAPPING is a dictionary."""
        assert isinstance(NEUROPROCMAPPING, dict)

    def test_neuroprocmapping_not_empty(self):
        """Test that NEUROPROCMAPPING is not empty."""
        assert len(NEUROPROCMAPPING) > 0

    def test_neuroprocmapping_contains_expected_tags(self):
        """Test that NEUROPROCMAPPING contains expected tags."""
        expected_tags = ["iafCell", "expTwoSynapse"]
        for tag in expected_tags:
            assert (
                tag in NEUROPROCMAPPING
            ), f"Expected tag '{tag}' not in NEUROPROCMAPPING"

    def test_can_add_custom_mapping(self):
        """Test that users can add custom mappings using dict operations."""
        # Store original value if it exists
        original_value = NEUROPROCMAPPING.get("customTag")

        # Add a custom mapping
        NEUROPROCMAPPING["customTag"] = "CustomProcess"

        # Verify it was added
        assert "customTag" in NEUROPROCMAPPING
        assert NEUROPROCMAPPING["customTag"] == "CustomProcess"

        # Cleanup: restore or remove
        if original_value is None:
            del NEUROPROCMAPPING["customTag"]
        else:
            NEUROPROCMAPPING["customTag"] = original_value

    def test_can_override_existing_mapping(self):
        """Test that users can override existing mappings."""
        # Store original value
        original_value = NEUROPROCMAPPING["iafCell"]

        # Override
        NEUROPROCMAPPING["iafCell"] = "NewCustomLIF"
        assert NEUROPROCMAPPING["iafCell"] == "NewCustomLIF"

        # Restore
        NEUROPROCMAPPING["iafCell"] = original_value

    def test_can_update_with_dictionary(self):
        """Test that users can update multiple mappings at once."""
        # Store original values
        original_lif = NEUROPROCMAPPING.get("iafCell")
        original_syn = NEUROPROCMAPPING.get("expTwoSynapse")

        # Update multiple at once
        custom_mappings = {"iafCell": "CustomLIF", "expTwoSynapse": "CustomSyn"}
        NEUROPROCMAPPING.update(custom_mappings)

        # Verify
        assert NEUROPROCMAPPING["iafCell"] == "CustomLIF"
        assert NEUROPROCMAPPING["expTwoSynapse"] == "CustomSyn"

        # Restore
        if original_lif is not None:
            NEUROPROCMAPPING["iafCell"] = original_lif
        if original_syn is not None:
            NEUROPROCMAPPING["expTwoSynapse"] = original_syn

    def test_standard_dict_operations_work(self):
        """Test that standard dictionary operations work."""
        # Test keys()
        keys = list(NEUROPROCMAPPING.keys())
        assert len(keys) > 0
        assert all(isinstance(k, str) for k in keys)

        # Test values()
        values = list(NEUROPROCMAPPING.values())
        assert len(values) > 0

        # Test items()
        items = list(NEUROPROCMAPPING.items())
        assert len(items) > 0
        assert all(isinstance(item, tuple) for item in items)

        # Test get with default
        result = NEUROPROCMAPPING.get("nonexistent", "default")
        assert result == "default"

        # Test in operator
        assert "iafCell" in NEUROPROCMAPPING
        assert "nonexistent" not in NEUROPROCMAPPING


class TestMappingFunctions:
    """Test suite for mapping module functions."""

    def test_get_mapping_returns_dict(self):
        """Test that get_mapping returns a dictionary."""
        mapping = get_mapping()
        assert isinstance(mapping, dict)

    def test_get_mapping_returns_copy(self):
        """Test that get_mapping returns a copy, not the original."""
        mapping = get_mapping()
        mapping["test_tag"] = "test_process"
        # Original should not be modified
        assert "test_tag" not in NEUROPROCMAPPING
        # Second call should also return clean copy
        mapping2 = get_mapping()
        assert "test_tag" not in mapping2

    def test_get_mapping_contains_expected_tags(self):
        """Test that get_mapping contains expected tags."""
        mapping = get_mapping()
        assert "iafCell" in mapping
        assert "expTwoSynapse" in mapping

    def test_get_process_for_tag_valid_tag(self):
        """Test get_process_for_tag with valid tag."""
        process = get_process_for_tag("iafCell")
        # Should return a Lava process class
        assert hasattr(process, "__name__")
        assert process.__name__ == "LIF"

    def test_get_process_for_tag_invalid_tag(self):
        """Test get_process_for_tag with invalid tag raises KeyError."""
        with pytest.raises(KeyError) as exc_info:
            get_process_for_tag("nonexistent_tag")
        assert "nonexistent_tag" in str(exc_info.value)
        assert "not found" in str(exc_info.value)

    def test_is_hardware_capable_returns_bool(self):
        """Test that is_hardware_capable returns a boolean."""
        result = is_hardware_capable()
        assert isinstance(result, bool)

    def test_list_available_tags_returns_list(self):
        """Test that list_available_tags returns a list."""
        tags = list_available_tags()
        assert isinstance(tags, list)

    def test_list_available_tags_contains_expected_tags(self):
        """Test that list_available_tags contains expected tags."""
        tags = list_available_tags()
        assert "iafCell" in tags
        assert "expTwoSynapse" in tags

    def test_register_mapping_adds_new_tag(self):
        """Test that register_mapping can add a new tag."""
        # Store original state
        original_value = NEUROPROCMAPPING.get("custom_test_tag")

        try:
            # Register new mapping
            register_mapping("custom_test_tag", "CustomProcess")

            # Verify it was added
            assert "custom_test_tag" in NEUROPROCMAPPING
            assert NEUROPROCMAPPING["custom_test_tag"] == "CustomProcess"
            assert get_process_for_tag("custom_test_tag") == "CustomProcess"
        finally:
            # Cleanup - ensure this runs even if assertions fail
            if original_value is None:
                NEUROPROCMAPPING.pop("custom_test_tag", None)
            else:
                NEUROPROCMAPPING["custom_test_tag"] = original_value

    def test_register_mapping_can_override_existing_tag(self):
        """Test that register_mapping can override existing tags."""
        # Store original value
        original_value = get_process_for_tag("iafCell")
        original_params = get_params_for_tag("iafCell")

        try:
            # Override
            register_mapping("iafCell", "NewCustomLIF")
            assert get_process_for_tag("iafCell") == "NewCustomLIF"
        finally:
            # Restore - ensure this runs even if assertion fails
            register_mapping("iafCell", original_value, params=original_params)


class TestLavaIntegration:
    """Test suite for Lava integration in mappings module."""

    def test_mapping_returns_lava_classes(self):
        """Test that mappings return Lava process classes."""
        from neuroml2loihi.mappings import get_process_for_tag

        lif_process = get_process_for_tag("iafCell")
        dense_process = get_process_for_tag("expTwoSynapse")

        # Should get Lava classes
        assert hasattr(lif_process, "__name__")
        assert hasattr(dense_process, "__name__")
        assert lif_process.__name__ == "LIF"
        assert dense_process.__name__ == "Dense"

    def test_mapping_values_are_classes(self):
        """Test that all mapping values resolve to Lava process classes."""
        from neuroml2loihi.mappings import get_mapping, get_process_for_tag

        mapping = get_mapping()

        for tag in mapping:
            # Input components (pulse generators, spike sources) have no
            # process of their own: they become spike rows / bias.
            if tag in INPUT_TAGS:
                continue
            # Use get_process_for_tag to handle both plain-class and dict formats
            process = get_process_for_tag(tag)
            assert hasattr(
                process, "__name__"
            ), f"Expected Lava class for tag '{tag}', got {type(process)}"

    def test_simulator_and_hardware_mappings_use_consistent_types(self):
        """Test that simulator and hardware mappings use consistent types."""
        from neuroml2loihi.mappings import get_mapping, get_process_for_tag

        # Get the mapping (will be either simulator or hardware based on
        # availability)
        mapping = get_mapping()

        # All resolved process classes should be types
        for tag in mapping:
            if tag in INPUT_TAGS:
                continue
            proc = get_process_for_tag(tag)
            assert isinstance(
                proc, type
            ), f"Expected process class for '{tag}', got {type(proc)}"

    def test_default_iafcell_mapping_is_derived(self):
        """The default iafCell mapping is a mapping function, not constants."""
        from neuroml2loihi.mappings import (
            get_mapping_function,
            get_params_for_tag,
            get_process_for_tag,
        )

        assert get_process_for_tag("iafCell").__name__ == "LIF"
        assert callable(get_mapping_function("iafCell"))
        # No hard-coded constants any more
        assert get_params_for_tag("iafCell") == {}

    def test_paper_v1_mappings_restore_constants(self):
        """use_paper_v1_mappings() brings back the static v1 constants."""
        from neuroml2loihi.mappings import (
            PAPER_V1_CONSTANTS,
            get_mapping_function,
            get_params_for_tag,
            use_paper_v1_mappings,
        )

        use_paper_v1_mappings("hw")
        assert get_params_for_tag("iafCell") == PAPER_V1_CONSTANTS["hw"]
        assert get_params_for_tag("iafCell") == {"vth": 131071, "du": 49, "dv": 8}
        assert get_mapping_function("iafCell") is None


class TestAutomaticInitialization:
    """Test suite for automatic mapping initialization."""

    def test_get_process_for_tag_auto_initializes(self):
        """Test that get_process_for_tag auto-initializes without
        explicit get_mapping call."""
        # Import in a way that simulates fresh import
        from neuroml2loihi.mappings import get_process_for_tag

        # Should not raise RuntimeError, should work immediately
        process = get_process_for_tag("iafCell")
        assert hasattr(process, "__name__")
        assert process.__name__ == "LIF"

    def test_list_available_tags_auto_initializes(self):
        """Test that list_available_tags auto-initializes without
        explicit get_mapping call."""
        from neuroml2loihi.mappings import list_available_tags

        # Should not raise RuntimeError, should work immediately
        tags = list_available_tags()
        assert isinstance(tags, list)
        assert "iafCell" in tags
        assert "expTwoSynapse" in tags

    def test_register_mapping_auto_initializes(self):
        """Test that register_mapping auto-initializes without
        explicit get_mapping call."""
        from neuroml2loihi.mappings import (
            NEUROPROCMAPPING,
            get_process_for_tag,
            register_mapping,
        )

        # Store original value using dict.get()
        original_value = NEUROPROCMAPPING.get("test_auto_init_tag")

        try:
            # Should not raise RuntimeError, should work immediately
            register_mapping("test_auto_init_tag", "TestProcess")

            # Verify it was registered
            assert get_process_for_tag("test_auto_init_tag") == "TestProcess"
        finally:
            # Cleanup
            if original_value is None:
                # Remove if it didn't exist before
                NEUROPROCMAPPING.pop("test_auto_init_tag", None)
            else:
                NEUROPROCMAPPING["test_auto_init_tag"] = original_value
