"""The package's example movie (the `example-data` spec).

`load_example_movie` is what the tutorial tracks. These tests pin what the spec promises
about it while it returns the synthetic placeholder: it can be tracked as returned, it is
the same on every call, it describes itself honestly, it needs no network, and it is the
same movie the end-to-end tests use.
"""

import socket

import numpy as np
import pytest

from tests.conftest import BASELINE_INFERENCE_PARAMS, REPO_ROOT
from torch_tracking.example_data import ExampleMovie, load_example_movie

pytestmark = pytest.mark.l2


def test_the_tracker_accepts_the_example_movie_as_returned(untrained_checkpoint, device):
    from torch_tracking.tracker import CellTracker

    movie = load_example_movie()
    tracker = CellTracker(
        checkpoint_path=str(untrained_checkpoint),
        device=device,
        mpp=movie.mpp,
        verbose=False,
        **BASELINE_INFERENCE_PARAMS,
    )
    # No reshaping or conversion: the arrays go in exactly as returned.
    tracker.preprocess_movie(movie=movie.X, annotation=movie.y)
    tracker.track_cells()

    assert tracker.y_tracked.shape == movie.y.shape
    assert tracker.get_lineage_dict()


def test_two_calls_return_the_same_movie():
    first, second = load_example_movie(), load_example_movie()
    np.testing.assert_array_equal(first.X, second.X)
    np.testing.assert_array_equal(first.y, second.y)
    assert first.X.dtype == second.X.dtype and first.y.dtype == second.y.dtype
    assert (first.mpp, first.description, first.lineage) == (
        second.mpp, second.description, second.lineage,
    )


def test_the_placeholder_says_it_is_synthetic_and_not_a_division_demo():
    description = load_example_movie().description
    assert "synthetic" in description.lower()
    assert "not a demonstration of division detection" in description


def test_the_placeholder_needs_no_network(monkeypatch):
    def refuse(*args, **kwargs):
        raise OSError("network access attempted")

    monkeypatch.setattr(socket, "socket", refuse)
    monkeypatch.setattr(socket, "create_connection", refuse)

    movie = load_example_movie()
    assert isinstance(movie, ExampleMovie)


def test_the_example_and_the_test_fixture_are_one_movie(synthetic_movie):
    example = load_example_movie()
    np.testing.assert_array_equal(example.X, synthetic_movie.X)
    np.testing.assert_array_equal(example.y, synthetic_movie.y)
    # The fixture keys its lineage by str (as after a .trk JSON round trip); the example
    # uses the tracker's integer keys. Same tracks either way.
    assert example.lineage == {int(k): v for k, v in synthetic_movie.lineage.items()}
    # And there is no second definition left behind in the test tree.
    assert not (REPO_ROOT / "tests" / "data" / "synthetic_movie.py").exists()
