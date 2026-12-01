# Training

This page covers training a tracking model: what you need, how to launch and resume a
run, what a run writes, and how the training loop behaves. Every setting, with its
command-line flag, accepted values and default, is listed once, on the
{class}`~torch_tracking.training.TrainingConfig` reference page.

## Before you start

- **Data.** Training reads a directory holding `train_proc.zarr` and `val_proc.zarr`,
  converted from `.trks` archives as described in {doc}`data_formats`. The model was
  trained on DynamicNuclearNet-tracking, which currently has no public distribution
  route; see {doc}`model_access`.
- **A GPU.** Training is meant to run on a GPU; CPU *inference* is supported, CPU training
  is not (see [Known limits](#known-limits)). On a shared machine, say which card is yours
  with `CUDA_VISIBLE_DEVICES`: the default device, `cuda`, is card 0.
- **Memory.** Each dataloader worker holds its own copy of the training arrays in RAM,
  about 15 GB per worker for DynamicNuclearNet-tracking, so the default number of workers
  needs on the order of 60 to 80 GB of RAM. Lower `--num-workers` on a busy machine.

## Launching a run

From the command line. No source file needs editing:

```bash
export CUDA_VISIBLE_DEVICES=0

torch-tracking-train --data-dir ~/.deepcell/tracking
# the same thing without the installed command:
python -m torch_tracking.training --data-dir ~/.deepcell/tracking
```

`--data-dir` has no default, because there is no location that is right on every machine.
Every setting is also a flag, named after the setting with underscores as hyphens, and
`--help` lists them all. For example, a shorter run with a different loss:

```bash
torch-tracking-train --data-dir ~/.deepcell/tracking --max-epochs 30 \
    --loss focal_wcce --class-weights 1 10 100 --checkpoint-dir ./my_run/
```

From Python, the same run is a configuration object and one call to
{func}`~torch_tracking.training.run_training`:

```python
from torch_tracking.training import TrainingConfig, run_training

config = TrainingConfig(data_dir="~/.deepcell/tracking", max_epochs=30, device="cuda")
trainer = run_training(config)   # builds the model and dataloaders, trains, returns the Trainer
```

To assemble the pieces yourself, {class}`~torch_tracking.training.Trainer` takes exactly
four arguments: `Trainer(model, train_loader, val_loader, config)`. The configuration is a
`TrainingConfig`, not a dictionary, and the trainer builds its own optimizer and learning
rate schedule from it.

Three values are fixed by the entry point rather than configured, because they must match
what the tracker uses at inference: the graph radius (`utils.DISTANCE_THRESHOLD`), the
window length (`track_length`) and the stride between windows. They are dataloader
arguments, not settings.

`class_weights` applies to the `wcce` and `focal_wcce` losses. The `focal` loss has no use
for weights: asking for them from `TrackingLoss` directly is an error, and the trainer
prints a note that the recorded weights have no effect.

## What a run writes

Beneath `--checkpoint-dir` (default `./checkpoints/`), in a folder named for the start
time:

| File | Contents |
| --- | --- |
| `config.json` | Every setting the run used, including the loss class weights and the seed |
| `checkpoint_epoch_NNNN.pt` | One per finished epoch. All are kept unless `--max-checkpoints N` caps them to the most recent N |
| `best_model.pt` | A copy of the checkpoint for the best epoch. Never removed by the cap |
| `training_history.json` | Per-epoch training and validation metrics, plus `best_epoch`, `best_value` and `stopping_metric`. Written when the run ends; if a run is killed, the same lists are in the latest checkpoint |

TensorBoard logs go to `--log-dir` (default `./logs/`). With `--no-log-and-save` a run
writes none of this, and still runs to the end.

`best_model.pt` can be passed straight to
`CellTracker(checkpoint_path="path/to/best_model.pt")`: the trainer builds the model with
the architecture the tracker loads.

### Checkpoint contents

Each `checkpoint_epoch_NNNN.pt`, and `best_model.pt`, is a dictionary:

| Key | Description |
| --- | --- |
| `epoch` | Index of the last **completed** epoch (0-based). A resumed run continues at `epoch + 1` |
| `model_state_dict` | `model.state_dict()`; load with `model.load_state_dict()` |
| `optimizer_state_dict` | Optimizer state |
| `scheduler_state_dict` | Learning-rate schedule state, or `None` for `scheduler='none'` |
| `scaler_state_dict` | Gradient-scaler state; empty when the scaler is disabled (`float32`) |
| `early_stopping_state` | `best_value`, `counter` and `should_stop` of the early-stopping tracker |
| `stopping_metric` | Name of the metric that selected the best epoch |
| `best_metric` | Best value of that metric so far, at the end of this epoch. (Older checkpoints call this `best_val_loss`; `load_checkpoint` reads either.) |
| `best_epoch` | Epoch index of that best value, or `None` before any epoch has improved |
| `train_history`, `val_history` | Lists of per-epoch metric dicts up to and including this epoch |

The metrics in each dict are `loss`, `accuracy`, and `precision_class_{0,1,2}`,
`recall_class_{0,1,2}`, `f1_class_{0,1,2}`, for the class order
`[different, same, mitosis]`. `loss` is each batch's loss as `TrackingLoss` returns it,
pooled across batches with each weighted by how many entries it graded (padding is not
graded). The training metrics also carry `grad_norm`, `grad_norm_max` and `clip_engaged`
(see [Gradient norm](#gradient-norm)).

## Resuming a run

To continue an interrupted run, call
{meth}`trainer.load_checkpoint(path) <torch_tracking.training.Trainer.load_checkpoint>`
and then `trainer.train()`. Training resumes with the epoch *after* the one the checkpoint
recorded, and restores the optimizer, the learning-rate schedule, the gradient scaler and
the early-stopping counter. A checkpoint from before schedule state was recorded holds
none; the trainer says so and restarts the schedule from the optimizer's current rate.

## Choosing the best epoch

`--stopping-metric` names the validation metric that picks the best epoch, drives early
stopping and drives the plateau scheduler. The default is `loss`, which is minimized.
Every other metric (`accuracy` and the `precision_class_*`, `recall_class_*` and
`f1_class_*` keys) is maximized, and the direction is applied consistently to all three.
An unrecognized name is rejected when the trainer is built, with the list of valid names.

Validation loss is only a weak ranking of epochs by validation daughter-class F1 (rank
correlation about -0.40 across 297 epochs in seven past runs), but that is **not evidence
of accuracy left on the table**; see [Known limits](#known-limits). Every epoch is kept by
default, so the claim can be retested against the real evaluation.

### Reproducing a run

Pass `--seed N` and the same configuration gives the same recorded metrics on CPU (GPU
kernels can still differ in the last bits). With no `--seed`, a seed is drawn and written
to `config.json`, so the run can be repeated afterwards:

```bash
torch-tracking-train --data-dir ~/.deepcell/tracking --seed 1234
```

### What a recorded loss means

The loss is the weighted cross-entropy per graded entry. Every loss recorded by earlier
versions of this package is **one third of the per-entry cross-entropy**, because it was
also averaged over the three classes: multiply an earlier loss by 3 to compare it with a
later one. Earlier validation losses were also computed at full precision while training
ran in reduced precision; validation now runs at the same precision as training, so the
two losses of an epoch come from one numeric path. Neither change moves the epoch a run
selects.

### Gradient norm

Each epoch's training history records `grad_norm` (mean gradient norm before clipping),
`grad_norm_max`, and `clip_engaged` (whether any batch reached `--clipnorm`), so whether
clipping ever mattered is answered by the run itself.

## How training works

This section is the contract behind the recipe above, for anyone reading or changing the
training code.

### The configuration

`TrainingConfig` is a dataclass with one field per setting, and the only configuration
channel: no file is read at run time. Three properties are guaranteed and tested:

- **It is recorded completely.** `to_dict()` is built from the dataclass fields, so every
  setting appears in the run's `config.json`, including `class_weights`. A field cannot be
  added without being recorded.
- **Every field is read.** A setting no code path reads is removed, not left to be set in
  the belief that it acts.
- **Every field is a flag.** The parser is generated from the fields, and the reference
  page's list is generated from the same help text, so a new field is settable from the
  command line and documented with no further edit.

Choices (optimizer, scheduler, loss, precision, stopping metric) are checked when the
`Trainer` is built, by `validate_config`. A bad value raises `ValueError` naming the value
and the accepted set, rather than failing later as a missing attribute.

Two settings that look alike are separate: `gamma` is the focal-loss focusing parameter,
and `step_gamma` is the learning-rate multiplier of the `step` scheduler. The `exp`
scheduler uses `decay`. `weight_decay` is passed to both optimizers.

### The entry points

From highest to lowest level:

- `torch-tracking-train` (also `python -m torch_tracking.training`) runs `main(argv)`,
  which returns an exit status. `config_from_args(argv)` parses to a `TrainingConfig`
  without running anything, and `build_parser()` returns the parser.
- `run_training(config)` builds the model (`build_model`, whose architecture is fixed to
  what `CellTracker` loads) and the dataloaders, trains, and returns the `Trainer`. It
  seeds the run before building the model, so the initial weights are covered too.
- `Trainer(model, train_loader, val_loader, config)`, for a caller who assembles the
  pieces.

No card index is written in source: the device is whatever `--device` names.

### The trainer

The constructor:

- validates the configuration (above);
- builds the optimizer and scheduler from it;
- builds `TrackingLoss`, passing `class_weights` only to the loss modes that apply them;
- moves the model and loss to `config.device`;
- draws a seed if the configuration has none, records it as `config.seed`, and seeds the
  framework, NumPy and Python's random streams from it;
- sets up mixed precision for that device's type: `bfloat16` and `float16` autocast with
  a gradient scaler, while `float32` disables both;
- resolves once whether `stopping_metric` is minimized or maximized, and gives that to
  best-epoch selection, early stopping and the plateau scheduler;
- when `log_and_save` is on, creates the run's checkpoint and log folders, writes
  `config.json` and opens a TensorBoard writer. When it is off none of that happens.

`train_epoch()` walks the training loader with the model in training mode. Per batch: a
forward pass under autocast (the model returns **probabilities**, which `TrackingLoss`
requires), the loss, then a finite-loss check. A batch whose loss is NaN or infinite is
skipped with a message naming the batch, **before** any gradient scaling, so the scaler is
never left half-updated. For a finite loss: a scaled backward pass, unscaling, gradient
clipping (`clipnorm`, 0 disables), the scaler and optimizer steps, and a metrics update.
The gradient norm is measured before clipping on every batch; a batch whose norm is not
finite is left out of `grad_norm` and `grad_norm_max`.

`validate()` has the same shape without a backward pass, with gradients off and the model
in evaluation mode. It **runs under the same autocasting as `train_epoch()`**, so an
epoch's training and validation losses are computed at the same precision. A batch with a
NaN loss is skipped.

`save_checkpoint(is_best=False)` writes `checkpoint_epoch_NNNN.pt` (zero-padded to four
digits) for the epoch just completed and, when `is_best`, copies it to `best_model.pt`. It
does nothing when `log_and_save` is off. It applies `max_checkpoints`: only the most recent
N per-epoch files are kept, by epoch number, and `best_model.pt` is never pruned.

`load_checkpoint(checkpoint_path)` restores the model, optimizer, learning-rate schedule,
gradient scaler, early-stopping counter, best value, best epoch and both histories, and
sets the current epoch to the checkpoint's epoch **plus one**.

`train()` loops over the remaining epochs: train, validate, step the scheduler, decide
whether the epoch is the best, decide early stopping, save the checkpoint, log to
TensorBoard and print a summary.

- **Scheduler**: the plateau scheduler is stepped with the validation value of
  `stopping_metric`, in the direction that metric improves; every other scheduler is
  stepped with no argument.
- **Best epoch**: an epoch is best if its validation `stopping_metric` improves on the best
  so far, in the metric's direction.
- **Early stopping**: only when `enable_early_stopping` is on. It is decided before the
  epoch's checkpoint is written, so the checkpoint holds the counter as it stood after that
  epoch.
- **Every epoch writes a checkpoint**, best or not.
- **History**: `training_history.json` is written at the end, when `log_and_save` is on.

## Known limits

- **Selection by validation loss is not where the accuracy is.** Validation loss ranks
  epochs only weakly against validation daughter-class F1 (rank correlation about -0.40
  over 297 epochs in seven runs), but that F1 is a per-edge classification, not the metric
  this project is judged on. Traced over the 444 ground-truth divisions of the `val` split
  at the baseline checkpoint, a *perfect* daughter-class head would raise pooled division
  F1 by about **+0.006**, against a sampling standard error of about **0.012** on that
  split: half a standard error. The default rule (minimize validation loss) is therefore
  kept, and every epoch is retained so the finding can be retested.
- **Division detection is reachable only through a birth.** About 30.6% of true daughter
  edges on the `val` split are never offered to it, although the model had already given
  those edges a median daughter probability of about 0.99. This is the larger lever (a
  ceiling of about +0.018 on `val`, an upper bound and not a forecast) and lies in the
  tracker's assignment step, not in training; see {doc}`how_it_works` and {doc}`internals`.
- **Reproducibility.** A run is seeded from `--seed` (or a seed it draws and records in
  `config.json`). The same seed and configuration give the same recorded metrics on CPU;
  GPU kernels may still differ in the last bits. Runs recorded by earlier versions of this
  package carry no seed and cannot be reproduced.
- **Comparing losses with earlier runs.** Multiply a loss recorded by an earlier version by
  3 before comparing it (see [What a recorded loss means](#what-a-recorded-loss-means)).
  Earlier validation losses were also computed at full precision while training ran in
  reduced precision, so they are not directly comparable even after rescaling. The epoch an
  earlier run selected is unaffected by the rescale.
- **Recorded validation losses are pooled by graded entries**, not by batch size, so they
  differ slightly from those recorded before that was changed.
- **CPU training is not a supported mode.** The device type follows `--device`, so a CPU
  run works in tests, but only CPU *inference* is a project guarantee.
