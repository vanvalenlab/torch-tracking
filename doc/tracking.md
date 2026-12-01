# Tracking your movies

This page covers tracking a movie of your own: what to give the tracker, what it gives
back, and which settings are worth changing. For a first run on the example movie, see
the {doc}`tutorial`. For what the model does inside, see {doc}`how_it_works`. Every
parameter and its default is listed once, on the
{class}`~torch_tracking.tracker.CellTracker` reference page.

## What you need

The tracker takes two arrays:

| Input | Shape | dtype | Description |
| --- | --- | --- | --- |
| `movie` | `(T, H, W, 1)` | float | The fluorescent nuclear time-lapse. One channel. |
| `annotation` | `(T, H, W, 1)` | int | Segmentation masks: each nucleus has its own integer label, background is `0`. |

`T` is the number of frames and `H`, `W` the image size in pixels. It also needs one
number, the movie's resolution in microns per pixel, which you pass as `mpp` when you
construct the tracker. Take it from your microscope's metadata. This package tracks but
does not segment: the masks come from you, for example from a segmentation model or
classical image processing.

## Running the tracker

```python
import numpy as np
from torch_tracking.tracker import CellTracker

movie = np.load("movie.npy")        # (T, H, W, 1), float
annotation = np.load("masks.npy")   # (T, H, W, 1), int

tracker = CellTracker(mpp=0.65)     # your movie's microns per pixel
tracker.preprocess_movie(movie=movie, annotation=annotation)
tracker.track_cells()

y_tracked = tracker.y_tracked          # tracked masks
lineage = tracker.get_lineage_dict()   # who came from whom
df = tracker.dataframe()               # one row per track
```

`CellTracker()` with no `checkpoint_path` downloads the published weights the first time,
which needs a HuggingFace token (see {doc}`model_access`). To use your own trained
checkpoint, pass `checkpoint_path="path/to/best_model.pt"`. If that file does not exist,
the tracker falls back to the published weights, so check the path.

Tracking runs on the CPU by default. To use a GPU, pass `device="cuda"`, or
`device="cuda:1"` for a particular card.

To track several movies with one tracker, call
{meth}`~torch_tracking.tracker.CellTracker.reset_state` between them.

## What you get back

**`tracker.y_tracked`** has the same shape as your masks and is at your movie's original
resolution. Each integer is one tracked cell: the same integer marks the same cell in
every frame. When a cell divides, its track ends and each daughter gets a new integer.

**`tracker.get_lineage_dict()`** returns a dict keyed by those same integers:

```python
{
    4: {
        'label': 4,
        'frames': [0, 1, 2, 3, 4],   # frames this cell appears in
        'parent': None,              # the label of the cell it divided from, if any
        'daughters': [5, 6],         # labels of its daughters, if it divided
        'frame_div': 5,              # the first frame its daughters appear in
        'capped': True,              # True if the track ended by dividing
    },
    5: {'label': 5, 'frames': [5, 6, 7, 8, 9], 'parent': 4, 'daughters': [], ...},
    ...
}
```

`parent` and `daughters` are labels, the same numbers as in `y_tracked`, so you can look
any of them up in the dict directly. A parent usually has two daughters but may have more:
multipolar divisions occur and are kept. This is the lineage format of `.trk` files and
the one {class}`~torch_tracking.metrics.TrackingMetrics` reads.

**`tracker.dataframe()`** returns a pandas DataFrame with one row per track and the
columns `label`, `daughters` and `frame_div`. You can add constant columns describing the
movie with the keyword arguments `cell_type`, `set`, `part` and `montage`, which helps
when combining tables from many movies.

## How the tracker decides

Each frame, the tracker solves an assignment problem. Every existing track is either
continued into a cell of the new frame or ended, and every cell of the new frame either
continues a track or starts a new one. Continuing a track into a cell costs
`1 - P(same cell)`, the model's confidence that they are the same cell. `birth` and `death`
are the costs of the two alternatives, on that same 0 to 1 scale, so the tracker only
starts or ends a track when no continuation is cheaper.

Whenever a new track starts, the tracker asks whether it is a daughter: if the model's
daughter probability between it and a not-yet-divided track exceeds `division`, the new
track is recorded as that track's daughter and the parent track ends. {doc}`how_it_works`
explains this in more detail.

## Choosing settings

The defaults are the values the published model was evaluated with, and most movies need
only `mpp` set. In order of how much they matter:

- **`mpp`** must be right for your microscope. The movie is rescaled by `mpp / 0.55` to the
  resolution the model was trained at, so a wrong value shrinks or enlarges every cell the
  model sees and degrades accuracy.
- **`division`** is the most influential threshold. Lower values find more divisions at the
  cost of more false ones. To choose it for your data, sweep it on a held-out movie with
  ground truth, using {func}`~torch_tracking.eval_sweep.sweep` or
  `python -m torch_tracking.eval_sweep`, and pick the value with the best division F1.
- **`birth`** and **`death`** rarely need changing, unless you see many spurious new tracks
  or tracks ending too early. They must stay below 1.0, the cost of continuing a track that
  has already divided; values at or above it are rejected.
- **`track_length`** is the number of past frames of each track shown to the model. The
  training data is built for its default, so change the two together or not at all.
- **`distance_threshold`** is the radius, in pixels at 0.55 µm/pixel, within which cells
  are connected in the model's graph. Training, inference and evaluation share it; leave it
  at its default unless you retrain.
- **`embedding_frames`** only trades memory for speed: lower it if you run out of GPU
  memory on a large movie. Results are identical.
