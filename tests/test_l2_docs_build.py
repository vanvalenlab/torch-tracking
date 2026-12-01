"""The documentation site builds cleanly, without credentials.

This is the credential-free half of the site's build checks (see the `documentation` spec
and doc/testing.md). It builds `doc/` with the tutorial's code cells switched off, so no
weights are downloaded, and with every warning treated as a failure, so a broken link,
reference or page fails here rather than on the published site. The other half, a full
build that runs the tutorial, needs an HF_TOKEN and is run when the site is published.
"""

import os
import re
import shutil
import subprocess
import sys

import pytest

import torch_tracking
from tests.conftest import REPO_ROOT

pytestmark = pytest.mark.l2

DOC_DIR = REPO_ROOT / "doc"

#: Build output and generated files that must never be copied into a scratch source tree.
_NOT_SOURCE = shutil.ignore_patterns("_build", "_generated", "jupyter_execute")


def _build(source_dir, out_dir):
    """Run sphinx-build on `source_dir` and return the completed process.

    Runs at low priority with capped threads (this is a shared server), with no
    HF_TOKEN, and with the tutorial's cells not executed.
    """
    env = {k: v for k, v in os.environ.items() if k != "HF_TOKEN"}
    for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        env.setdefault(var, "4")
    env["CUDA_VISIBLE_DEVICES"] = ""
    cmd = [
        "nice", "-n", "10", sys.executable, "-m", "sphinx",
        "-b", "html", "-W", "--keep-going", "-E", "-q",
        "-D", "nb_execution_mode=off",
        "-d", str(out_dir / ".doctrees"),
        str(source_dir), str(out_dir / "html"),
    ]
    return subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=600)


@pytest.fixture(scope="module")
def built_site(tmp_path_factory):
    out = tmp_path_factory.mktemp("site")
    result = _build(DOC_DIR, out)
    return result, out / "html"


def test_the_site_builds_without_warnings(built_site):
    result, _ = built_site
    assert result.returncode == 0, f"docs build failed:\n{result.stderr}\n{result.stdout}"


def test_a_broken_reference_fails_the_build(tmp_path):
    source = tmp_path / "doc"
    shutil.copytree(DOC_DIR, source, ignore=_NOT_SOURCE)
    index = source / "index.md"
    index.write_text(index.read_text() + "\nSee {doc}`no_such_page_exists`.\n")

    result = _build(source, tmp_path / "out")

    assert result.returncode != 0, "a reference to a missing page did not fail the build"
    assert "no_such_page_exists" in result.stderr + result.stdout


def test_the_site_names_this_package_and_its_version(built_site):
    result, html = built_site
    assert result.returncode == 0, result.stderr

    title = re.search(r"<title>(.*?)</title>", (html / "index.html").read_text(), re.S).group(1)
    assert "torch-tracking" in title
    assert "torch-mesmer" not in title

    options = (html / "_static" / "documentation_options.js").read_text()
    shown = re.search(r"VERSION:\s*'([^']*)'", options).group(1)
    assert shown == torch_tracking.__version__
