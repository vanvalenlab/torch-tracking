"""Every public docstring's example runs as written (the `documentation` spec).

Examples are written for a reader who installed the package and has their own data. This
test plays that reader: it runs each example in a fresh working directory holding a
`data/` folder laid out the way the examples describe, built from the synthetic movie:

    data/train.trks, data/val.trks, data/test.trks   (two movies each)
    data/<split>.zarr, data/<split>_proc.zarr, data/<split>.json   (converted)
    data/best_model.pt                                 (the untrained fixture)

Examples that construct `CellTracker()` with its default weights would download the
published checkpoint. Here that download is replaced by a copy of the untrained fixture,
so the test needs no credentials. That checks that each example *runs*; it says nothing
about accuracy (see tests/data/README.md).
"""

import inspect
import re
import shutil

import numpy as np
import pytest

from tests.test_l0_docstrings import PUBLIC_API, numpy_sections, public_object
from tests.test_l0_pure import write_trks

pytestmark = pytest.mark.l2

_IDS = [f"{module}.{name}" for module, name in PUBLIC_API]

_IMPORTS_TESTS = re.compile(r"^\s*(from|import)\s+tests\b", re.M)


def example_code(doc):
    """The code of a docstring's Examples section: its `>>>` and `...` lines, unprompted."""
    lines = []
    for line in numpy_sections(doc).get("Examples", []):
        stripped = line.lstrip()
        if stripped.startswith(">>>") or stripped.startswith("..."):
            lines.append(stripped[4:] if len(stripped) > 3 else "")
    return "\n".join(lines)


@pytest.fixture(scope="module")
def reader_data(tmp_path_factory, synthetic_movie, untrained_checkpoint):
    """A `data/` folder as a reader of the examples would have it."""
    from torch_tracking.preprocess import convert_trk_to_zarr

    root = tmp_path_factory.mktemp("reader")
    data = root / "data"
    data.mkdir()

    X_a, y_a = synthetic_movie.X, synthetic_movie.y
    X_b, y_b = np.flip(X_a, axis=2).copy(), np.flip(y_a, axis=2).copy()
    lineage = {int(k): v for k, v in synthetic_movie.lineage.items()}
    for split in ("train", "val", "test"):
        archive = write_trks(data / f"{split}.trks", ([X_a, X_b], [y_a, y_b]), [lineage, lineage])
        convert_trk_to_zarr(archive, out_dir=data, mpps=[0.55, 0.55])

    shutil.copy(untrained_checkpoint, data / "best_model.pt")
    return data


@pytest.fixture
def reader_workspace(tmp_path, reader_data, untrained_checkpoint, monkeypatch):
    """Run in a fresh copy of the reader's folder, with the weights download stubbed."""
    shutil.copytree(reader_data, tmp_path / "data")
    monkeypatch.chdir(tmp_path)

    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))

    def fake_download(repo_id, filename, local_dir, **kwargs):
        target = local_dir / filename if hasattr(local_dir, "joinpath") else f"{local_dir}/{filename}"
        from pathlib import Path

        Path(local_dir).mkdir(parents=True, exist_ok=True)
        shutil.copy(untrained_checkpoint, target)
        return str(target)

    import torch_tracking.tracker

    monkeypatch.setattr(torch_tracking.tracker, "hf_hub_download", fake_download)
    return tmp_path


@pytest.mark.parametrize(("module", "name"), PUBLIC_API, ids=_IDS)
def test_public_example_runs(module, name, reader_workspace):
    code = example_code(inspect.getdoc(public_object(module, name)) or "")
    assert code.strip(), f"{name} has no example to run"
    assert not _IMPORTS_TESTS.search(code), f"{name}'s example imports from the tests"
    exec(compile(code, f"<{module}.{name} example>", "exec"), {"__name__": "__example__"})


def test_the_readme_example_runs(reader_workspace):
    """The README's one example runs as written (weights download stubbed, as above)."""
    from tests.conftest import REPO_ROOT

    readme = (REPO_ROOT / "README.md").read_text()
    blocks = re.findall(r"```python\n(.*?)```", readme, re.S)
    assert len(blocks) == 1, "the README should carry exactly one Python example"
    assert not _IMPORTS_TESTS.search(blocks[0])
    exec(compile(blocks[0], "<README example>", "exec"), {"__name__": "__example__"})
