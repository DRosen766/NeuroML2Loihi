# Copilot Instructions (Repository Guidance for All Agents)

This file provides **long-lived guidance** for any coding agent (Copilot, Codex, humans) contributing to this repo.
It is **not** a request to implement the entire project in one shot. Contributions should be made **incrementally**
in small, testable pull requests (PRs), following the architecture and contracts defined below.

Treat the files in `docs/` as the source of truth for requirements and architecture.

---

## Project mission

Build an open-source toolchain that:
1. Parses NeuroML (`.nml`) and LEMS (`.xml`) model files into a unified internal representation (IR).
2. Assembles a runnable `Network` from that IR.
3. Runs the network on a selected backend:
   - Loihi 2 simulator backend
   - Loihi 2 hardware backend (when available)
4. Records standardized run artifacts (spikes, state traces, config metadata).
5. Provides analysis utilities:
   - Plot neural dynamics (raster plots, membrane traces, firing-rate summaries)
   - Compare outputs across backends and/or reference simulators

**Primary objective:** correctness + reproducibility across backends (not only speed).  
**Secondary objective:** clean modular design that supports future expansion (new neuron models, backends, plots).

---

## Contribution model (incremental development)

### How to work in this repo
- Prefer **small PRs** that complete a single “vertical slice” or isolated improvement.
- Each PR should leave the repo in a **working state** with tests passing.
- If implementing a new feature, add:
  - a minimal example in `examples/` (if applicable)
  - tests in `tests/`
  - documentation updates (README or `docs/`)

---

## Coding standards

### Language/tooling
- Python 3.10+
- Type hints everywhere practical
- Use `pytest` for tests
- Use `logging` in library code (avoid `print`; CLI may print summaries)
- Prefer a consistent formatter/linter setup (e.g., `ruff` + `black` or a single-tool equivalent)

### Error handling
- Fail fast with actionable error messages.
- Validate inputs early (schema checks).
- Use custom exceptions by pipeline stage:
  - `ParseError`, `CompileError`, `RunError`, `ArtifactError`

---

## Definition of Done (for any PR)

A PR is not “done” unless it includes:
1. Unit tests for new behavior
2. If the change affects the pipeline, at least one end-to-end test:
   - parse → assemble → run (sim backend stub if needed) → artifacts created
3. Documentation updates for user-facing behavior
4. Lint/format/test checks pass in CI

When Loihi tooling is unavailable in CI, provide:
- a mocked backend or a deterministic “stub simulator backend”
- contract tests ensuring artifact schema compatibility across backends

---

## When unsure

- Implement the smallest correct slice end-to-end.
- If requirements conflict, follow `docs/` and add a short ADR in `docs/adr/`.
- Do not add large features without tests and a minimal example.

---

## Non-goals (for now)

- Full coverage of all NeuroML/LEMS features on day 1
- Perfect biological fidelity immediately
- Performance optimization before correctness and reproducibility

Prefer a narrow supported subset, clearly documented, with a clean extension path.