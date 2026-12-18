"""Pytest configuration for global test selection behavior."""

from __future__ import annotations

import os
import re
from pathlib import Path

import pytest

# Only files that actually *import* the backends package need Lava at collection
# time and must be skipped when it is absent. We deliberately do NOT match bare
# ``HardwareBackend`` / ``SimulatorBackend`` word references: those also appear as
# plain string literals (e.g. ``metadata={"backend": "SimulatorBackend"}``) in
# Lava-mocked suites like ``test_experiment_no_lava.py``, which must run in CI.
_BACKEND_PATTERNS = [
    re.compile(r"\bfrom\s+neuroml2loihi\.backends\b"),
    re.compile(r"\bimport\s+neuroml2loihi\.backends\b"),
]


def _is_truthy(value: str | None) -> bool:
    if value is None:
        return False
    return value.strip().lower() in {"1", "true", "yes", "on"}


def _file_has_backend_references(path: Path) -> bool:
    try:
        content = path.read_text(encoding="utf-8")
    except OSError:
        return False

    return any(pattern.search(content) for pattern in _BACKEND_PATTERNS)


@pytest.fixture(autouse=True)
def _isolate_mapping_registry():
    """Restore the built-in mapping registry after every test.

    Tests register static/custom mappings; without this they would leak into
    later tests (and silently switch them to legacy assembly mode).
    """
    yield
    from neuroml2loihi.mappings import reset_mappings

    reset_mappings()


@pytest.fixture
def legacy_mappings():
    """Use the paper-v1 static mappings (v1 assembly) for one test."""
    pytest.importorskip("lava.proc.lif.process")
    from neuroml2loihi.mappings import use_paper_v1_mappings

    use_paper_v1_mappings("sim")
    return


def pytest_addoption(parser: pytest.Parser) -> None:
    parser.addoption(
        "--run-backend-tests",
        action="store_true",
        default=False,
        help=(
            "Run tests that reference backend implementations. "
            "Default is disabled. Can also be enabled with RUN_BACKEND_TESTS=true."
        ),
    )


def pytest_configure(config: pytest.Config) -> None:
    config.addinivalue_line(
        "markers",
        "backend: marks tests that reference backend implementations",
    )


def pytest_collection_modifyitems(
    config: pytest.Config, items: list[pytest.Item]
) -> None:
    run_backend_tests = config.getoption("--run-backend-tests") or _is_truthy(
        os.getenv("RUN_BACKEND_TESTS")
    )
    if run_backend_tests:
        return

    skip_backend = pytest.mark.skip(
        reason=(
            "Backend tests disabled by default. "
            "Use --run-backend-tests or set RUN_BACKEND_TESTS=true to enable."
        )
    )

    backend_file_cache: dict[Path, bool] = {}

    for item in items:
        path = Path(str(item.fspath))
        has_backend_refs = backend_file_cache.get(path)
        if has_backend_refs is None:
            has_backend_refs = _file_has_backend_references(path)
            backend_file_cache[path] = has_backend_refs

        if has_backend_refs:
            item.add_marker("backend")
            item.add_marker(skip_backend)
