.DEFAULT_GOAL := install

.PHONY: install lint test test-backend test-hardware test-compact ci profile docs docs-clean

install:
	python -m pip install --upgrade pip
	pip install -e ".[dev]" || pip install -e .
	pip install pytest pytest-cov

lint:
	ruff check src scripts examples tests

# NOTE: `test` (used by `make ci`) runs WITHOUT --run-backend-tests, so conftest.py
# skips every Lava/backend/hardware test module. The simulator/hardware/Lava-network
# execution path is therefore not exercised in CI (it needs a Lava install / hardware
# unavailable on GitHub-hosted runners). The coverage gate (fail_under=35 in
# pyproject.toml) reflects the pure-Python surface CI covers. Use `make test-backend`
# on a Lava-equipped machine to exercise the full path; raising the gate would require
# a self-hosted/Lava CI lane.
test:
	python -m pytest --cov=src/neuroml2loihi --cov-report=term-missing --cov-report=xml

test-backend:
	python -m pytest --run-backend-tests --cov=src/neuroml2loihi --cov-report=term-missing --cov-report=xml

test-hardware:
	python -m pytest --run-backend-tests -k hardware --cov=src/neuroml2loihi --cov-report=term-missing --cov-report=xml

test-compact:
	python -m pytest -q -rA --tb=no --disable-warnings --cov=src/neuroml2loihi --cov-report=xml

ci: install lint test

docs:
	python -m sphinx -b html docs docs/_build/html
	@echo "Docs built: docs/_build/html/index.html"

docs-clean:
	rm -rf docs/_build

profile:
	python -c 'import cProfile, runpy, signal; p=cProfile.Profile(); signal.signal(signal.SIGALRM, lambda *_: (_ for _ in ()).throw(TimeoutError("Profiling timed out after 30 seconds"))); signal.alarm(30); exec("try:\n    p.enable(); runpy.run_path(\"examples/full_sim_workflow.py\", run_name=\"__main__\")\nexcept TimeoutError as e:\n    print(e)\nfinally:\n    signal.alarm(0); p.disable(); p.dump_stats(\"profile.prof\")")'
	python scripts/profile_viewer.py profile.prof > text_profile.txt
	cat text_profile.txt


profile-notimeout:
	python -c 'import cProfile, runpy; p=cProfile.Profile(); p.enable(); runpy.run_path("examples/full_sim_workflow.py", run_name="__main__"); p.disable(); p.dump_stats("profile.prof")'
	python scripts/profile_viewer.py profile.prof > text_profile.txt
	cat text_profile.txt