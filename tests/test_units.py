"""Tests for NeuroML quantity parsing (no Lava required)."""

import pytest

from neuroml2loihi.mappings.units import PYNN_UNITS, parse_quantity


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("250.0pF", 250e-12),
        ("3pF", 3e-12),
        ("0.1nS", 0.1e-9),
        ("-50mV", -0.05),
        ("-50 mV", -0.05),
        ("1.5 ms", 1.5e-3),
        ("0.025ms", 25e-6),
        ("300.0ms", 0.3),
        ("1s", 1.0),
        ("100us", 100e-6),
        ("5pA", 5e-12),
        ("20.68nA", 20.68e-9),
        ("10000.0Hz", 1e4),
        ("1e-3 s", 1e-3),
        ("10000000000.0ms", 1e7),
        ("2 per_ms", 2e3),
    ],
)
def test_parse_quantity_units(text, expected):
    assert parse_quantity(text) == pytest.approx(expected, rel=1e-12)


def test_bare_numbers_pass_through():
    assert parse_quantity("0.1") == pytest.approx(0.1)
    assert parse_quantity(4) == 4.0


def test_bare_unit_multiplier_for_pynn_attributes():
    assert parse_quantity("20.0", bare_unit=PYNN_UNITS["time"]) == pytest.approx(0.02)
    assert parse_quantity("0.001", bare_unit=PYNN_UNITS["capacitance"]) == pytest.approx(1e-12)
    # An explicit unit wins over the bare-number convention.
    assert parse_quantity("1.5ms", bare_unit=PYNN_UNITS["voltage"]) == pytest.approx(1.5e-3)


@pytest.mark.parametrize("bad", ["", "abc", "5 parsecs", "1.0xV", "mV", True])
def test_invalid_quantities_raise(bad):
    with pytest.raises(ValueError, match="quantity|unit"):
        parse_quantity(bad)
