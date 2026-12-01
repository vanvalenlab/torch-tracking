# Configuration file for the Sphinx documentation builder.
#
# For the full list of built-in configuration values, see the documentation:
# https://www.sphinx-doc.org/en/master/usage/configuration.html

import torch_tracking

# -- Project information -----------------------------------------------------
# https://www.sphinx-doc.org/en/master/usage/configuration.html#project-information

project = 'torch-tracking'
copyright = '2026, Van Valen Lab'
author = 'Van Valen Lab'
# Read from the package so the site never shows a stale version. This is the same
# string as torch_tracking.__version__ (packaging metadata normalizes it differently).
release = torch_tracking.__version__
version = release

# -- General configuration ---------------------------------------------------
# https://www.sphinx-doc.org/en/master/usage/configuration.html#general-configuration

extensions = [
    "sphinx.ext.autosummary",
    "sphinx.ext.autodoc",
    "sphinx.ext.napoleon",
    "myst_nb",
]

templates_path = ['_templates']
exclude_patterns = ['_build', 'jupyter_execute', 'Thumbs.db', '.DS_Store']

autosummary_generate = True

# Give Markdown headings (down to ###) anchors, so pages can link to their own sections.
myst_heading_anchors = 3

# Render numpydoc "Attributes" sections as a single field list (like
# "Parameters"), instead of one ".. attribute::" directive per item.
napoleon_use_ivar = True

# -- Notebook execution (MyST-NB) --------------------------------------------
# The tutorial runs during the build, so its outputs always match the code.
# "cache" reuses outputs until a page changes. A cell error fails the build
# instead of publishing a tutorial with a traceback in it.
nb_execution_mode = "cache"
nb_execution_timeout = 300  # seconds
nb_execution_raise_on_error = True
nb_execution_show_tb = True  # print tracebacks to stderr
nb_scroll_outputs = True  # make long output boxes scrollable

# -- Options for HTML output -------------------------------------------------
# https://www.sphinx-doc.org/en/master/usage/configuration.html#options-for-html-output

html_theme = 'pydata_sphinx_theme'
html_title = "torch-tracking"
html_static_path = ['_static']
