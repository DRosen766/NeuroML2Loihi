# Tests

This directory contains the test suite for the NeuroML2Loihi toolchain.

## Structure

Tests are organized by module:
- `test_parsers.py` - Tests for NeuroML and LEMS parsers
- `test_ir.py` - Tests for intermediate representation (Graph, Configuration, Artifacts)
- `test_networks.py` - Tests for Network assembly and orchestration
- `test_backends.py` - Tests for backend compilation and execution
- `test_analysis.py` - Tests for plotting and visualization
- `test_comparison.py` - Tests for comparison metrics
- `test_cli.py` - Tests for CLI functionality
- `test_imports.py` - Basic import tests to verify package structure

## Running Tests

Run all tests:
```bash
pytest
```

Run specific test file:
```bash
pytest tests/test_parsers.py
```

Run with verbose output:
```bash
pytest -v
```

Backend-referenced tests are skipped by default. To enable them:

```bash
pytest --run-backend-tests
```

or:

```bash
RUN_BACKEND_TESTS=true pytest
```

## Test Strategy

- **Unit tests**: Test individual classes and functions in isolation
- **Integration tests**: Test interactions between modules
- **End-to-end tests**: Test complete pipeline from parsing to execution
- **Contract tests**: Ensure backend outputs match expected artifact schema

When Loihi tooling is unavailable, tests should use mocked backends or
deterministic stub simulators to verify correctness.
