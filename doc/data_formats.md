# Data formats

This page describes the files used for training and evaluation: the `.trks` archives
the data comes in, and the zarrs they are converted to. To track your own movie you need
none of this; the tracker takes two arrays, described in {doc}`tracking`.

## `.trks` archives

Training and evaluation data come as one `.trks` archive per split (`train.trks`,
`val.trks`, `test.trks`), a tar-based format from Caliban. Each is an uncompressed tar
holding three members:

- `raw.npy`: the movies, `(B, T, H, W, 1)`
- `tracked.npy`: their segmentation masks, the same shape
- `lineages.json` (or `lineage.json`): one lineage per movie, in the format
  {meth}`~torch_tracking.tracker.CellTracker.get_lineage_dict` returns

`B` is the number of movies, `T` the number of frames.

## Converting a split

Convert each archive once, from Python, with
{func}`~torch_tracking.preprocess.convert_trk_to_zarr`:

```python
from pathlib import Path
from torch_tracking.preprocess import convert_trk_to_zarr

data_dir = Path("~/.deepcell/tracking").expanduser()
for split in ("train", "val", "test"):
    convert_trk_to_zarr(data_dir / f"{split}.trks", out_dir=data_dir)
```

There is no command-line form. For each `<split>.trks` this writes three files into
`out_dir` (which must already exist), or beside the archive when `out_dir` is omitted:

- `<split>.zarr`: `X`, `y` and `mpp` at the movies' native resolution, which is what
  evaluation reads
- `<split>_proc.zarr`: the per-cell features and lineages the training dataloader reads
  (below)
- `<split>.json`: the corrected lineage of every movie

Both zarrs are written together or not at all: each is staged as `<name>.partial` in the
output directory and renamed into place once both are complete.

### Each movie's resolution

Conversion needs each movie's resolution in µm/pixel, and never assumes one. It comes from
one of two places:

- **`mpps=`**: a sequence with exactly one value per movie, for example
  `mpps=[0.55, 0.65]`. When given, nothing else is read.
- **`data-source.npz`**: otherwise, a file of exactly that name **beside the `.trks`
  file** (not in `out_dir`). It is keyed by split name (`train`, `val`, `test`); each
  value is a per-movie metadata array whose **third column (index 2)** is that movie's
  resolution.

If neither is available, or the number of resolutions differs from the number of movies,
conversion fails naming what is missing. The resolutions are stored in both zarrs, so
nothing after conversion needs `data-source.npz`.

## The processed zarr

`<split>_proc.zarr` holds exactly four arrays, plus the lineage:

| Key | Shape | Content |
| --- | --- | --- |
| `appearances` | `(B, T, N, 32, 32, 1)` | a 32x32 crop centered on each nucleus |
| `morphologies` | `(B, T, N, 3)` | area, perimeter, eccentricity |
| `centroids` | `(B, T, N, 2)` | Y and X centroid coordinates, in pixels at 0.55 µm/pixel |
| `mpp` | `(B,)` | each movie's declared resolution, µm/pixel, as float64 |

`N` is the largest number of cells in any frame of any movie; unused slots are all zero.
Features are extracted after each movie is rescaled by `mpp / 0.55`, so every cell is seen
at 0.55 µm/pixel whatever resolution its movie declares. Anything reading a split without
`mpp` fails rather than assume a resolution, so a zarr converted before `mpp` was recorded
must be regenerated.

The corrected lineage of every movie is stored in the zarr's attributes under `lineages`.
A processed zarr without it is rejected by the dataloader with an error naming it; no
sibling `.json` is read in its place. Neither the training targets nor the spatial graph
is stored: the dataloader builds both, window by window.

The frame-indexed arrays are chunked as one movie by one training window
(`convert_trk_to_zarr(..., track_length=8)`), so reading a window touches at most two
chunks. Convert with the same `track_length` the dataloader will sample with.

## Training targets

The dataloader builds each sample's `labels` from the lineage when the sample is drawn,
for just the frames in that window: `(track_length - 1, N, N)`, one matrix per step from
a frame to the next.

Rows are the cells of one frame (the tracks) and columns are the cells of the next frame
(the candidates). An entry is graded only when both of its slots carry a cell: the row's
cell in the first frame and the column's cell in the next.

| Value | Meaning |
| --- | --- |
| `1` | same cell: the cell is in both frames |
| `2` | daughter: from a dividing parent to each daughter, at the parent's final frame |
| `0` | different cell: both slots carry a cell and they are not the same cell |
| `-1` | padding, ignored by the loss: the row has no cell in the first frame, or the column has none in the next |

A slot with no cell, whether unused capacity, a cell not yet born, or a cell that has
ended, holds all-zero features, so all of them are padding. Two consequences are
deliberate: a newborn cell's column is graded in the step into its first frame (it is not
any existing track), and a cell that ends has its row graded in its last frame (it matches
no candidate). The `2` entries are written after padding, so padding can never erase one.
A parent may have more than two daughters, and each gets its `2`.

The validation and test dataloaders are unshuffled and unaugmented. Only the training
loader shuffles and augments. See {class}`~torch_tracking.loader.TrkDataset` for what each
sample holds.
