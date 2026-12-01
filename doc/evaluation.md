# Evaluation

This page covers measuring a checkpoint against a split with ground truth: how to run an
evaluation, what each metric means, and how results are combined across movies. The
recorded results are on the {doc}`accuracy` page.

## Running an evaluation

You need a checkpoint file and a split directory holding `<split>.zarr` and
`<split>.json`, as written by {func}`~torch_tracking.preprocess.convert_trk_to_zarr` (see
{doc}`data_formats`). From the command line:

```bash
python -m torch_tracking.eval \
    --checkpoint path/to/best_model.pt \
    --split-dir ~/.deepcell/tracking
```

This evaluates the `test` split and writes one row per movie to
`metrics/eval_results.csv`. Pass `--output-dir` to write elsewhere, `--split` to evaluate
a different split, and `--device` to choose a device; evaluation runs on the CPU by
default and never needs a GPU. The tracking parameters (`--division`, `--birth`,
`--death`, `--track-length`, `--distance-threshold`) are passed to the tracker, and
`--help` lists every flag.

The same evaluation from Python is {func}`~torch_tracking.eval.evaluate`, which returns
the results as well as writing them:

```python
from torch_tracking.eval import evaluate

result = evaluate(checkpoint_path="best_model.pt", split_dir="~/.deepcell/tracking")
print(result.pooled)          # pooled division F1, aa_accuracy, te_accuracy
result.per_movie              # one row per movie
```

To look at the tracking by eye, pass `--write-movies` (or `write_movies=True`): a GIF per
movie, the tracked masks beside the ground truth, is written beneath `--movies-dir`.

## The metrics

- **Division precision, recall and F1** measure how often a true division is reproduced
  exactly: the same parent *and* the same set of daughters. A division whose parent is
  found but whose daughters are wrong or incomplete (a "mismatch") counts against both
  recall and precision, as a missed division and as a false positive. Earlier versions of
  this package dropped mismatches from the score entirely, which made division F1 look
  better than it was without any change to the tracker.
- **`aa_accuracy`** is association accuracy: the fraction of frame-to-frame links between
  cells that the tracker gets right.
- **`te_accuracy`** is target effectiveness, after Hayashida et al. 2020: the fraction of
  each ground-truth track's cells captured by the single result track that best covers it.
  Despite the column name, it is not an accuracy of track *ends*.

Cells in the result are matched to ground-truth cells by how much their masks overlap.
The `threshold` (the `--threshold` flag) is the overlap a pair needs to count as the same
cell; see {class}`~torch_tracking.metrics.TrackingMetrics`. A division that is off by a
single frame still counts as correct.

### Pooling across movies

All three metrics are pooled across movies by summing each metric's numerator and
denominator over every movie and dividing once, with
{func}`~torch_tracking.eval.pooled_metrics`. This is deliberately **not** the average of
the per-movie ratios, which gives a different answer: averaging weights a movie with a
handful of cells as heavily as one with hundreds. A movie whose own ratio is undefined
(no divisions to find, say) still contributes its counts.

In formulas, with *c* correct, *m* mismatched, *p* false-positive and *n* missed
divisions summed over the split:

- recall = *c* / (*c* + *n* + *m*)
- precision = *c* / (*c* + *p* + *m*)
- F1 = 2 · precision · recall / (precision + recall)

## Choosing thresholds

`division` is the tracker's most influential threshold. To choose it on your own data,
sweep it on a held-out split with {func}`~torch_tracking.eval_sweep.sweep`, or from the
command line:

```bash
python -m torch_tracking.eval_sweep \
    --checkpoint path/to/best_model.pt \
    --split-dir ~/.deepcell/tracking
```

Results, one row per movie and combination of thresholds, are saved to
`metrics/postprocess_sweep.csv`. Pick the value with the best pooled division F1, and keep
the test split for the final measurement rather than for choosing.

## How evaluation works

This section is the contract behind the commands above, for anyone reading or changing
the evaluation code.

- **Loading.** `split_dir` must hold `<split>.zarr` (the movies `X` and ground-truth masks
  `y`) and `<split>.json` (the ground-truth lineages, indexed by movie position). A missing
  file raises `FileNotFoundError` naming it, rather than failing later.
- **Which frames.** Each movie's extent is the count of its frames that hold any labelled
  pixel (`build_indices`, via `utils.count_nonempty_frames`), computed once, before the
  loop. It is the exclusive end of the occupied frames, so every non-empty frame is
  evaluated, including the last. The training dataloader derives its extent from the same
  rule.
- **One tracker per movie.** A fresh `CellTracker` is constructed for every movie, so no
  state carries across movies and the order of evaluation cannot affect any result.
- **Resolution.** Each tracker is constructed with the movie's declared `mpp`, read from
  the split's `mpp` array, so the movie is rescaled exactly as conversion did. A zarr
  holding no `mpp` raises `ValueError` rather than assume 0.55 µm/pixel.
- **Lineage keys.** Both lineages are re-keyed by integer before scoring, because JSON
  object keys are always strings while `get_lineage_dict()` returns integer keys.
- **Aggregation.** Each movie's `TrackingMetrics(...).stats` becomes one row; the
  per-movie ratio columns are derived from its counts, and `pooled_metrics` pools the count
  columns. Results are written to `<output_dir>/eval_results.csv`, and `pretty_print`
  prints all three pooled metrics.
- **No fixed paths.** Neither `eval` nor `eval_sweep` reads a path written in source, and
  importing either module evaluates nothing. `eval_sweep` imports the frame-extent rule
  rather than redefining it.
