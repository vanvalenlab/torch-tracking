# torch-tracking

A PyTorch implementation of a graph neural network (GNN) cell tracker for live-cell fluorescence time-lapse microscopy. The model assigns consistent track IDs to nuclei across frames, detects cell divisions (mitosis), and handles cell births and deaths.

This is a PyTorch port of the cell tracking model from [Caliban](https://www.biorxiv.org/content/10.1101/803205v3), originally implemented in TensorFlow.

> **Note:** this package performs tracking only — you supply the segmentation masks.

## Documentation

Installation, access to the model weights, a tutorial, guides to tracking, training and
evaluation, and the API reference are in the documentation:
**[doc/](doc/)**.
<!-- When the documentation site is published, replace the link above with its URL. -->

## Installation

```bash
git clone https://github.com/vanvalenlab/torch-tracking.git
cd torch-tracking
pip install .
pip install -r requirements.txt
```

The published model weights are downloaded from [HuggingFace](https://huggingface.co/vanvalenlab) on first use and need a read token set as `HF_TOKEN`. Use of the weights is subject to license terms. See the model access page of the documentation for both.

## Example

Track the example movie that comes with the package:

```python
from torch_tracking.example_data import load_example_movie
from torch_tracking.tracker import CellTracker

movie = load_example_movie()

tracker = CellTracker(mpp=movie.mpp)   # your movie's microns per pixel
tracker.preprocess_movie(movie=movie.X, annotation=movie.y)
tracker.track_cells()

y_tracked = tracker.y_tracked          # tracked masks: one label per cell, in every frame
lineage = tracker.get_lineage_dict()   # each track's frames, parent and daughters
```

To track your own movie, pass its array as `movie`, its segmentation masks as
`annotation`, and its pixel size as `mpp`. The documentation's tracking guide explains the
inputs, the outputs and which settings matter.
