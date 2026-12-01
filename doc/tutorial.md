---
jupytext:
  text_representation:
    extension: .md
    format_name: myst
    format_version: 0.13
    jupytext_version: 1.16.7
kernelspec:
  display_name: Python 3 (ipykernel)
  language: python
  name: python3
---

# Tutorial

## Introduction

This tutorial guides you through tracking cells with this package. To track a movie of
your own, you will need three things:

1. **The time-lapse fluorescence image of your nuclei.** This can be a live-cell nuclear
   dye such as Hoechst, or a genetically encoded fluorescent marker such as an H2B
   fluorescent-protein fusion.
2. **A segmentation mask of the nuclei in every frame.** This package tracks but does not
   segment, so the masks come from you: for example from a segmentation model such as
   Cellpose or Mesmer, or from classical image processing. The accuracy figures on the
   {doc}`accuracy` page were measured on hand-corrected masks, so expect lower accuracy
   with masks from any segmentation model.
3. **The pixel size of your image** in microns per pixel (mpp). Check your image metadata
   for this value. The model works at 0.55 microns per pixel and rescales your movie to
   match.

This tutorial uses an example movie that comes with the package, so you can run it
before you have data of your own. The model's weights are downloaded from HuggingFace the
first time, which needs a read token: see {doc}`model_access`.

```{code-cell} ipython3
:tags: [remove-cell]

# Stop here, with directions, if there is no HuggingFace token: the tutorial would
# otherwise fail deep inside the weights download.
from huggingface_hub import get_token

if get_token() is None:
    raise RuntimeError(
        "This tutorial downloads the published model weights, which needs a HuggingFace "
        "read token. Set HF_TOKEN (or run `huggingface-cli login`); see the model access "
        "page (doc/model_access.md) for how to get one."
    )
```

## The example movie

{func}`~torch_tracking.example_data.load_example_movie` returns a movie, its segmentation
masks, its pixel size and a description of what it shows:

```{code-cell} ipython3
from torch_tracking.example_data import load_example_movie

movie = load_example_movie()
print(movie.description)
print("movie:", movie.X.shape, movie.X.dtype)
print("masks:", movie.y.shape, movie.y.dtype)
print("pixel size:", movie.mpp, "microns per pixel")
```

The arrays are `(frames, height, width, 1)`: one channel, frames first. Your own movie
and masks need the same layout.

```{note}
For now the example is a synthetic placeholder, drawn by code rather than imaged, until a
real example movie is published. It shows how the tracker is used and what it returns. It
is too simple to judge accuracy by, and it is not a demonstration of division detection.
To judge whether the model suits your data, compare your cells, imaging interval and
resolution with [what the model was trained on](how_it_works.md#what-the-model-was-trained-on).
```

## Tracking

Create a tracker with the movie's pixel size, give it the movie and its masks, and track.
With no `checkpoint_path`, the tracker uses the published weights. It runs on the CPU
unless you pass `device="cuda"`.

```{code-cell} ipython3
from torch_tracking.tracker import CellTracker

tracker = CellTracker(mpp=movie.mpp)
tracker.preprocess_movie(movie=movie.X, annotation=movie.y)
tracker.track_cells()
```

## The results

`tracker.y_tracked` holds the tracked masks: the same shape as the masks you gave it, with
each cell carrying one label in every frame it appears in.

```{code-cell} ipython3
import numpy as np

y_tracked = tracker.y_tracked
print("tracked masks:", y_tracked.shape)
print("tracks:", len(np.unique(y_tracked)) - 1)  # every label except background 0
```

Side by side, the movie and its tracked masks, where each track keeps its color from frame
to frame:

```{code-cell} ipython3
import matplotlib.pyplot as plt

frames = [0, len(y_tracked) // 2, len(y_tracked) - 1]
fig, axes = plt.subplots(2, len(frames), figsize=(9, 6))
for column, frame in enumerate(frames):
    axes[0, column].imshow(movie.X[frame, ..., 0], cmap="gray")
    axes[0, column].set_title(f"frame {frame}")
    axes[1, column].imshow(y_tracked[frame, ..., 0], cmap="tab10", vmin=0, vmax=9,
                           interpolation="nearest")
for ax in axes.flat:
    ax.set_xticks([])
    ax.set_yticks([])
axes[0, 0].set_ylabel("movie")
axes[1, 0].set_ylabel("tracked masks")
plt.tight_layout()
```

The lineage records, for every track, the frames it appears in and where it came from.
Its keys are the labels in `y_tracked`, and `parent` and `daughters` are labels too:

```{code-cell} ipython3
from pprint import pprint

lineage = tracker.get_lineage_dict()
pprint(lineage)
```

The same information as a table, one row per track:

```{code-cell} ipython3
tracker.dataframe()
```

## Next steps

- To track your own movies, and choose settings for them, see {doc}`tracking`.
- To understand what the model is doing, see {doc}`how_it_works`.
- To measure accuracy against ground truth, see {doc}`evaluation`.
- For every function's arguments, see the {doc}`api_reference`.
