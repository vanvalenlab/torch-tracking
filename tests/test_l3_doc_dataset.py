"""The site's description of the training data matches the dataset's own record.

doc/how_it_works.md states the cell lines, resolutions and frame intervals of
DynamicNuclearNet-tracking as static text, because most people who build the site do not
have the dataset. This checks that text against `data-source.npz`, and so needs the
dataset: it skips without it, like the rest of L3.
"""

import re

import numpy as np
import pytest

from tests.conftest import REPO_ROOT

pytestmark = pytest.mark.l3

#: The page's cell-line names, against the `specimen` column of data-source.npz.
SPECIMEN_NAMES = {
    "HeLa-S3": "HeLa",
    "RAW264.7": "RAW264",
    "NIH-3T3": "3T3",
    "PC-3": "PC-3",
    "HEK293": "HEK293",
}


def _metadata(dataset_dir):
    source = dataset_dir / "data-source.npz"
    if not source.exists():
        pytest.skip(f"{source} not found")
    d = np.load(source, allow_pickle=True)
    return np.concatenate([d[split] for split in d.files])


def _table_rows(text, first_header):
    section = text.split(f"| {first_header} |", 1)[1].split("\n\n", 1)[0]
    rows = {}
    for line in section.splitlines()[2:]:
        name, count = (cell.strip() for cell in line.strip("|").split("|"))
        rows[name] = int(count)
    return rows


def test_the_documented_training_data_matches_its_metadata(dataset_dir):
    meta = _metadata(dataset_dir)  # columns: filename, experiment, pixel_size, ...
    text = (REPO_ROOT / "doc" / "how_it_works.md").read_text()

    lines = _table_rows(text, "Cell line")
    recorded = {name: int((meta[:, 5] == SPECIMEN_NAMES[name]).sum()) for name in lines}
    assert lines == recorded
    assert sum(lines.values()) == len(meta)

    resolutions = _table_rows(text, "Resolution (µm/pixel)")
    assert resolutions == {
        r: int((meta[:, 2].astype(str) == r).sum()) for r in resolutions
    }

    missing = sum(1 for step in meta[:, 4] if step is None or str(step) in ("", "None", "nan"))
    assert re.search(rf"\b{missing} of the movies have no recorded interval", text)
