"""Sphinx configuration for the NeuroML2Loihi documentation.

Build locally with::

    pip install -e ".[docs]"
    make docs          # from the repo root
    # or: sphinx-build -b html docs docs/_build/html
"""

from __future__ import annotations

import os
import sys
from datetime import date

# Make the package importable for autodoc without requiring an install.
sys.path.insert(0, os.path.abspath("../src"))

# -- Project information -----------------------------------------------------

project = "NeuroML2Loihi"
author = "NeuroML2Loihi Contributors"
copyright = f"{date.today().year}, {author}"

# Pull the version straight from the package so docs never drift from code.
try:
    from neuroml2loihi import __version__ as release
except Exception:  # pragma: no cover - fallback if import side effects fail
    release = "1.0.0"
version = ".".join(release.split(".")[:2])

# -- General configuration ---------------------------------------------------

extensions = [
    "sphinx.ext.autodoc",
    "sphinx.ext.autosummary",
    "sphinx.ext.napoleon",  # Google/NumPy-style docstrings
    "sphinx.ext.viewcode",  # "[source]" links
    "sphinx.ext.intersphinx",
    "myst_parser",  # render the existing Markdown guides
]

templates_path = ["_templates"]
exclude_patterns = ["_build", "Thumbs.db", ".DS_Store", "diagrams/*.md"]

# Accept both .md (MyST) and .rst sources.
source_suffix = {
    ".rst": "restructuredtext",
    ".md": "markdown",
}

# -- Autodoc / autosummary ---------------------------------------------------

autosummary_generate = True
autodoc_default_options = {
    "members": True,
    "undoc-members": True,
    "show-inheritance": True,
    "member-order": "bysource",
}
autodoc_typehints = "description"
autoclass_content = "both"  # merge class + __init__ docstrings

# Heavy / hard-to-install third-party deps are mocked so the docs build fast and
# reliably anywhere (e.g. GitHub Actions) without the full scientific/hardware
# stack. Lava in particular is not pip-installable and must always be mocked.
autodoc_mock_imports = [
    "lava",
    "torch",
    "elephant",
    "neo",
    "quantities",
]

# -- Napoleon ----------------------------------------------------------------

napoleon_google_docstring = True
napoleon_numpy_docstring = False
napoleon_include_init_with_doc = False
napoleon_use_rtype = True
# Dataclass "Attributes:" sections as :ivar: fields, so they do not duplicate
# the attribute entries autodoc generates for the dataclass fields.
napoleon_use_ivar = True

# -- MyST --------------------------------------------------------------------

myst_enable_extensions = [
    "colon_fence",
    "deflist",
    "fieldlist",
    "linkify",
    "substitution",
]
myst_heading_anchors = 3

# -- Intersphinx -------------------------------------------------------------

intersphinx_mapping = {
    "python": ("https://docs.python.org/3", None),
    "numpy": ("https://numpy.org/doc/stable/", None),
    "networkx": ("https://networkx.org/documentation/stable/", None),
}

# -- HTML output -------------------------------------------------------------

html_theme = "furo"
html_title = f"NeuroML2Loihi {version}"
html_static_path = ["_static"]

# Light theme only: pin the palette to light and hide the light/dark toggle.
# Furo has no single "force light" switch, so force-light.js keeps the theme on
# "light" and force-light.css hides the toggle control.
html_css_files = ["force-light.css"]
html_js_files = ["force-light.js"]
