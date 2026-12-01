# How the tracker is built

This page is for anyone reading or changing `torch_tracking/tracker.py`. It explains how
the pieces of {class}`~torch_tracking.tracker.CellTracker` fit together. What each
internal method does is in that method's docstring, beside its code; this page tells the
story that runs across them. For the model itself, see {doc}`how_it_works`.

## Before tracking: preparing the movie

{meth}`~torch_tracking.tracker.CellTracker.preprocess_movie` runs once per movie:

1. **Validate.** Movie and masks must both be rank 4, with the same shape apart from the
   channel axis.
2. **Clean the labels.** `_clean_labels` gives every cell a label that no other cell uses
   anywhere in the movie, so two unrelated cells can never collide in a lookup. A copy of
   these masks at the original resolution is kept as `y_original`; the tracked masks are
   built from it at the end.
3. **Rescale** the movie and masks by `mpp / 0.55` to the model's resolution.
4. **Extract features** (`_extract_features`): each cell's appearance crop, morphology and
   centroid, and each frame's adjacency matrix, all padded to the largest number of cells
   in any frame. This also builds `id_to_idx` and `idx_to_id` (below).
5. **Embed** every cell of every frame once (`_compute_embeddings`), a few frames at a
   time to bound memory. The embeddings are reused for the rest of tracking; the model is
   never asked to embed a frame again.

## Tracking: one frame at a time

{meth}`~torch_tracking.tracker.CellTracker.track_cells` starts one track per cell of
frame 0 (`_initialize_tracks`), then decides each later frame in turn (`_track_frame`):

```text
  track histories            cells of frame t
  (last track_length          (embeddings and
   frames of each track)       centroids)
          |                         |
          +------------+------------+
                       |
                       v
        model.inference_forward  -->  P(different), P(same), P(daughter)
                       |              for every (track, cell) pair
                       v
        cost = 1 - P(same)   (a track that has divided costs 1.0 everywhere)
                       |
                       v
        four-part cost matrix  -->  linear_sum_assignment (Hungarian algorithm)
                       |
                       v
        _update_tracks: continue tracks, start new ones,
                        look for each new track's parent,
                        then correct the divisions
```

Only at the very end are the masks relabeled: every cell's track label is recorded in
`relabel_map` as tracking proceeds, and one pass over `y_original` turns it into
`y_tracked`.

## The four-part cost matrix

With `N` scored tracks and `M` cells in the frame, `_build_cost_matrix` makes one
`(N + M) x (N + M)` matrix, so that the solver can also choose to end a track or start
one:

```text
                  M cells                      N columns
             +-------------------------+-------------------------+
             |                         |                         |
    N tracks |  assignment             |  death                  |
             |  1 - P(same) per pair   |  `death` on diagonal,   |
             |                         |  1.0 elsewhere          |
             +-------------------------+-------------------------+
             |                         |                         |
    M rows   |  birth                  |  "Mordor"               |
             |  `birth` on diagonal,   |  transpose of the       |
             |  1.0 elsewhere          |  assignment block       |
             +-------------------------+-------------------------+
```

- A track matched in the **assignment** block continues into that cell.
- A track matched in the **death** block ends; its diagonal cost is `death`, so a track
  ends only when no cell is cheaper.
- A cell matched in the **birth** block starts a new track, at cost `birth`.
- The bottom-right block makes the square problem solvable and never holds a real
  assignment.

Lower cost means more likely. `birth` and `death` must stay below 1.0: a capped
(already divided) track costs 1.0 to every cell, and the division logic relies on ending
such a track being cheaper than continuing it.

## Divisions

A division is only ever found through a birth. When a cell starts a new track,
`_get_parent` looks among the tracks that have not yet divided for the one with the
highest daughter probability for that cell, and accepts it if that probability exceeds
`division`. The new track is recorded as its daughter. A track that begins in the same
frame is never chosen, so a newborn sibling cannot be named its sister's parent.

After all of a frame's assignments, `_update_tracks` corrects the divisions:

- every track that has daughters is **capped**: it has divided, its `frame_div` is set,
  and from the next frame on it costs 1.0 to every cell;
- if the solver also continued the parent into a cell of this same frame (which happens
  when one daughter looks like a continuation of its parent), that cell is moved out of the
  parent into a new daughter track of its own.

A parent may have **more than two daughters**: multipolar divisions occur in the data and
each daughter is kept. If moving a cell out of the parent would leave the parent with no
frames, the tracker raises an error rather than keep an empty track.

The cost of this design: a daughter that the solver links onto its parent in a frame where
no sibling is born is never offered to `_get_parent`, so that division is missed. It is the
largest remaining source of missed divisions (see the known limits in {doc}`training`).

## Numbers, labels and positions

Three kinds of index are in play, and mixing them up is the classic bug here:

- **Track numbers** are the keys of `self.tracks`: 0, 1, 2, ..., assigned only by
  `_create_new_track` and never reused. `daughters` and `parent` inside `self.tracks` hold
  track numbers.
- **Labels** are what users see: a track's label is its number plus one, because 0 is the
  background of a mask. `y_tracked`, the keys of `get_lineage_dict()`, and the `parent` and
  `daughters` it exports are all labels. The conversion happens on export, in
  `get_lineage_dict` and `_track_review_dict`.
- **Positions** index arrays. `id_to_idx[(frame, cell_label)]` is a cell's position in the
  padded feature arrays and `idx_to_id` is the reverse. The rows of a frame's cost matrix
  are positions too: row `r` is track `predictions["track_ids"][r]`, and that list is the
  only mapping from rows to track numbers.

## One track's record

Each entry of `self.tracks`:

| Key | Type | Description |
| --- | --- | --- |
| `label` | `int` | The track's exported label: its number plus one |
| `frames` | `list[int]` | The frames the track is present in |
| `frame_labels` | `list[int]` | The cell's label in each of those frames, before relabeling |
| `daughters` | `list[int]` | Track numbers of its daughters |
| `capped` | `bool` | True once the track has divided; it then accepts no more cells |
| `frame_div` | `int` or `None` | The frame its daughters first appear in |
| `parent` | `int` or `None` | Track number of the track it divided from |
| `embedding` | `numpy.ndarray`, `(K, D)` | Its embedding in each of its `K` frames |
| `centroid` | `numpy.ndarray`, `(K, 2)` | Its centroid in each of its `K` frames |
