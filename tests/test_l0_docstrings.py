"""The promised public API and its docstrings (the `documentation` spec).

`PUBLIC_API` is the list the spec fixes: these objects are documented in full on the API
reference page, and everything else is internal. Each one's docstring must use numpy-style
sections, describe exactly the parameters the object accepts, and carry an example.
"""

import importlib
import inspect
import re

import pytest

pytestmark = pytest.mark.l0

#: The promised public API, as (module under torch_tracking, object name). Keep this in
#: step with the `documentation` spec and doc/api_reference.rst; a test checks the latter.
PUBLIC_API = (
    ("tracker", "CellTracker"),
    ("example_data", "load_example_movie"),
    ("preprocess", "convert_trk_to_zarr"),
    ("loader", "create_trk_dataloaders"),
    ("loader", "TrkDataset"),
    ("training", "TrainingConfig"),
    ("training", "Trainer"),
    ("training", "run_training"),
    ("eval", "evaluate"),
    ("eval", "EvaluationResult"),
    ("eval", "pooled_metrics"),
    ("eval_sweep", "sweep"),
    ("metrics", "TrackingMetrics"),
    ("eval", "create_timelapse_gif"),
    ("model", "GNNTrackingModel"),
)

_IDS = [f"{module}.{name}" for module, name in PUBLIC_API]


def public_object(module, name):
    return getattr(importlib.import_module(f"torch_tracking.{module}"), name)


def numpy_sections(doc):
    """Split a docstring into its numpy-style sections: {heading: [lines]}.

    A heading is a line followed by a line of dashes of the same length.
    """
    lines = doc.splitlines()
    sections, current = {}, None
    i = 0
    while i < len(lines):
        line = lines[i]
        nxt = lines[i + 1] if i + 1 < len(lines) else ""
        if line.strip() and re.fullmatch(r"-{3,}", nxt.strip()) and len(nxt.strip()) == len(line.strip()):
            current = line.strip()
            sections[current] = []
            i += 2
            continue
        if current is not None:
            sections[current].append(line)
        i += 1
    return sections


def documented_parameters(doc):
    """Names in the `Parameters` section: unindented `name : type` (or bare `name`) lines."""
    names = []
    for line in numpy_sections(doc).get("Parameters", []):
        if line and not line[0].isspace():
            for name in line.split(" : ", 1)[0].split(","):
                names.append(name.strip())
    return names


def accepted_parameters(obj):
    names = []
    for p in inspect.signature(obj).parameters.values():
        if p.kind is p.VAR_POSITIONAL:
            names.append(f"*{p.name}")
        elif p.kind is p.VAR_KEYWORD:
            names.append(f"**{p.name}")
        else:
            names.append(p.name)
    return names


@pytest.mark.parametrize(("module", "name"), PUBLIC_API, ids=_IDS)
def test_public_docstring_uses_numpy_sections(module, name):
    doc = inspect.getdoc(public_object(module, name)) or ""
    assert doc, f"{name} has no docstring"
    assert not re.search(r"^\s*(Args|Arguments|Returns|Raises|Attributes):\s*$", doc, re.M), (
        f"{name} still has a Google-style section heading"
    )
    assert numpy_sections(doc), f"{name} has no numpy-style section"


@pytest.mark.parametrize(("module", "name"), PUBLIC_API, ids=_IDS)
def test_public_docstring_describes_exactly_the_accepted_parameters(module, name):
    obj = public_object(module, name)
    documented = documented_parameters(inspect.getdoc(obj) or "")
    accepted = accepted_parameters(obj)
    assert sorted(documented) == sorted(accepted), (
        f"{name}: undocumented {sorted(set(accepted) - set(documented))}, "
        f"documented but not accepted {sorted(set(documented) - set(accepted))}"
    )


@pytest.mark.parametrize(("module", "name"), PUBLIC_API, ids=_IDS)
def test_public_docstring_has_an_example(module, name):
    sections = numpy_sections(inspect.getdoc(public_object(module, name)) or "")
    assert any(line.lstrip().startswith(">>>") for line in sections.get("Examples", [])), (
        f"{name} has no Examples section with code"
    )


#: The tracker's internal methods whose behavior is explained beside the code rather than
#: on a page of the site (the spec's "notes about a single private method live beside it").
TRACKER_INTERNALS = (
    "_clean_labels", "_extract_features", "_compute_embeddings", "_initialize_tracks",
    "_create_new_track", "_track_frame", "_get_cost_matrix", "_build_cost_matrix",
    "_fetch_tracked_features", "_update_tracks", "_get_parent", "_get_frame",
    "_get_cells_in_frame", "_get_feature", "_get_frame_features", "_track_review_dict",
)


@pytest.mark.parametrize("method", TRACKER_INTERNALS)
def test_tracker_internal_method_explains_itself(method):
    from torch_tracking.tracker import CellTracker

    doc = inspect.getdoc(getattr(CellTracker, method))
    assert doc and doc.strip(), f"CellTracker.{method} has no docstring"


def test_the_api_reference_page_lists_exactly_the_public_api():
    """doc/api_reference.rst documents the promised list, and presents nothing else."""
    from tests.conftest import REPO_ROOT

    text = (REPO_ROOT / "doc" / "api_reference.rst").read_text()
    listed, module = set(), None
    for line in text.splitlines():
        if line.startswith(".. currentmodule::"):
            module = line.split("::", 1)[1].strip().removeprefix("torch_tracking.")
        elif re.fullmatch(r"   [A-Za-z_]\w*", line):
            listed.add((module, line.strip()))
    assert listed == set(PUBLIC_API)
