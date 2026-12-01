"""What the documentation site's pages say (the `documentation` spec).

These read the pages under doc/ as text and pin facts the spec requires them to state
correctly - facts that earlier versions of the documentation got wrong.
"""

import re

import pytest

from tests.conftest import REPO_ROOT

pytestmark = pytest.mark.l0

DOC_DIR = REPO_ROOT / "doc"


def page(name):
    return (DOC_DIR / name).read_text()


# --------------------------------------------------------------------------- how_it_works


def test_the_model_explanation_states_the_neighborhood_and_morphology_correctly():
    text = page("how_it_works.md")
    assert "89 pixels" in text
    assert "connected to itself" in text
    assert "perimeter" in text
    for stale in ("64 pixels", "circumference"):
        assert stale not in text, f"how_it_works.md still says {stale!r}"


def test_the_model_explanation_describes_how_the_embeddings_are_combined():
    text = page("how_it_works.md")
    assert "concatenated" in text
    assert "flattened and stacked" not in text


def test_the_model_explanation_gives_eight_frames_of_history():
    text = page("how_it_works.md")
    assert "eight frames before the frame being tracked" in text
    assert "previous 7" not in text


def test_no_page_limits_a_division_to_two_daughters():
    for path in DOC_DIR.glob("*.md"):
        text = path.read_text()
        assert "two new tracks are created" not in text, path.name
        assert not re.search(r"divides? into two(?! or more)", text), path.name


# --------------------------------------------------------------------------- tracking


def test_the_tracking_page_restates_no_parameter_table():
    """Parameters and defaults are stated once, in CellTracker's docstring."""
    import inspect

    from torch_tracking.tracker import CellTracker

    params = [p for p in inspect.signature(CellTracker).parameters]
    text = page("tracking.md")
    for name in params:
        assert not re.search(rf"^\|\s*`{name}`\s*\|", text, re.M), (
            f"tracking.md restates `{name}` in a table; link to the API reference instead"
        )
    assert "torch_tracking.tracker.CellTracker" in text, "tracking.md does not link the reference"


# --------------------------------------------------------------------------- evaluation


def test_te_accuracy_is_described_as_target_effectiveness():
    """The column keeps its published name, but it measures target effectiveness."""
    text = page("evaluation.md")
    entry = re.search(r"\*\*`te_accuracy`\*\*.*?(?=\n- |\n\n)", text, re.S).group(0)
    assert "target effectiveness" in entry and "Hayashida" in entry
    for path in DOC_DIR.glob("*.md"):
        for sentence in re.split(r"(?<=[.!?])\s", path.read_text()):
            if re.search(r"track[- ]end accuracy", sentence, re.I):
                assert re.search(r"\bnot\b", sentence), f"{path.name} calls it {sentence!r}"


# --------------------------------------------------------------------------- accuracy


def _comparison_rows(text, marker):
    """The first table after `marker`, as {row name: [the four figure cells]}."""
    lines = text.split(marker, 1)[1].splitlines()
    start = next(i for i, line in enumerate(lines) if line.startswith("|"))
    table = []
    for line in lines[start:]:
        if not line.startswith("|"):
            break
        table.append(line)
    rows = {}
    for line in table:
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if len(cells) == 5 and re.match(r"\d", cells[1]):
            rows[cells[0].split()[0].strip("`")] = cells[1:]
    return rows


def test_the_accuracy_page_quotes_the_recorded_figures():
    """The site's table and metrics/PROVENANCE.md must state the same numbers."""
    site = _comparison_rows(page("accuracy.md"), "## Against the reference")
    record = _comparison_rows(
        (REPO_ROOT / "metrics" / "PROVENANCE.md").read_text(), "### Against the reference"
    )
    assert site and site == record


def test_no_page_quotes_the_segmentation_inclusive_reference_row():
    """Only the `Caliban - GT` row is a fair comparison; `Caliban - Caliban` is never quoted."""
    for path in DOC_DIR.glob("*.md"):
        for line in path.read_text().splitlines():
            if "Caliban - Caliban" in line:
                assert not re.search(r"\b0\.\d{2,}", line), f"{path.name} quotes it: {line!r}"


# --------------------------------------------------------------------------- every page


def test_no_page_imports_from_the_tests():
    """Examples on the site must run for a reader who installed the package."""
    for path in DOC_DIR.glob("*.md"):
        assert not re.search(r"^\s*(from|import)\s+tests\b", path.read_text(), re.M), path.name


def test_the_dataset_is_never_called_by_the_segmentation_models_name():
    """DynamicNuclearNet-tracking is the data; DynamicNuclearNet is a segmentation model."""
    for path in DOC_DIR.glob("*.md"):
        text = path.read_text().replace("\n", " ")
        for sentence in re.split(r"(?<=[.!?])\s", text):
            if re.search(r"DynamicNuclearNet(?!-tracking)", sentence):
                assert "segment" in sentence, f"{path.name}: {sentence.strip()!r}"


# --------------------------------------------------------------------------- the README


def test_the_site_is_the_only_home_for_documentation():
    """No parallel documentation file sits beside the README at the top of the repository."""
    import shutil
    import subprocess

    if shutil.which("git") is None or not (REPO_ROOT / ".git").exists():
        pytest.skip("not a git checkout; the tracked file list is unavailable")
    tracked = subprocess.run(
        ["git", "ls-files", "--", "*.md"], cwd=REPO_ROOT, capture_output=True, text=True, check=True
    ).stdout.split()
    top_level = sorted(path for path in tracked if "/" not in path)
    assert top_level == ["README.md"], f"documentation outside the site: {top_level}"


def test_the_readme_restates_no_settings_table():
    readme = (REPO_ROOT / "README.md").read_text()
    for heading in ("Training Settings", "Inference Hyperparameters"):
        assert heading not in readme, f"the README restates the {heading} table"
    assert not re.search(r"^\| `\w+` ", readme, re.M), "the README has a parameter table"
    assert "](doc/" in readme, "the README does not link to the documentation"
