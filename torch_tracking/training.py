"""Training loop, training configuration and the command-line entry point for it.

Launch a run with `python -m torch_tracking.training --data-dir <dir>` (or the installed
`torch-tracking-train` command). Every setting in `TrainingConfig` is also a flag; run with
`--help` for the list. See the README's Training section for a worked recipe.
"""

import argparse
import dataclasses
import datetime
import inspect
import json
import math
import random
import re
import shutil
import time
import typing
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Optional

import numpy as np
import torch
from torch import nn
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

from torch_tracking.loader import create_trk_dataloaders
from torch_tracking.loss import LOSSES, WEIGHTED_LOSSES, TrackingLoss
from torch_tracking.model import GNNTrackingModel
from torch_tracking.utils import (
    DISTANCE_THRESHOLD,
    OPTIMIZERS,
    SCHEDULERS,
    EarlyStopping,
    MetricsTracker,
    check_choice,
    create_optimizer,
    create_scheduler,
    metric_direction,
)

#: Accepted values of `TrainingConfig.data_precision`.
PRECISIONS = ('bfloat16', 'float16', 'float32')

_CHECKPOINT_PATTERN = re.compile(r'checkpoint_epoch_(\d+)\.pt$')


def seed_everything(seed):
    """Seed the framework, the numerical library and Python's own stream from one value.

    Dataloader workers need no separate call: PyTorch derives each worker's seed from the
    framework seed in force when the loader's iterator is created, and the framework's
    stream is what this seeds. (It also seeds every visible GPU.)
    """
    random.seed(seed)
    np.random.seed(seed % (2 ** 32))
    torch.manual_seed(seed)


def resolve_seed(seed):
    """The seed a run uses: the one given, or a fresh draw so the run can still be repeated."""
    if seed is not None:
        return seed
    return random.SystemRandom().randrange(2 ** 31)


def _setting(default, help, **extra):
    """A configuration field whose `help` text also documents its command-line flag."""
    metadata = {'help': help, **extra}
    if isinstance(default, list):
        return field(default_factory=lambda: list(default), metadata=metadata)
    return field(default=default, metadata=metadata)


@dataclass
class TrainingConfig:
    """Everything that distinguishes one training run from another.

    Every field is recorded in the run's ``config.json``, is read by some code path, and
    is settable from the command line as ``--<field-name>``, with underscores as hyphens.
    Pass it to :func:`run_training`, or to :class:`Trainer` with a model and dataloaders.

    The ``Parameters`` below are generated from each field's own help text, the same
    text ``torch-tracking-train --help`` prints, so the two cannot disagree.
    """
    data_dir: Optional[str] = _setting(
        None, 'directory holding train_proc.zarr and val_proc.zarr (required)', required=True)
    optimizer: str = _setting('radam', f'one of {", ".join(OPTIMIZERS)}')
    scheduler: str = _setting('reduce_on_plateau', f'one of {", ".join(SCHEDULERS)}')
    device: str = _setting(
        'cuda', "torch device; on a shared machine pick the card with CUDA_VISIBLE_DEVICES")
    checkpoint_dir: str = _setting('./checkpoints/', 'parent directory for per-run checkpoint folders')
    log_dir: str = _setting('./logs/', 'parent directory for per-run TensorBoard logs')
    step_size: int = _setting(5, "epochs between decays under the 'step' scheduler")
    step_gamma: float = _setting(
        0.1, "learning-rate multiplier at each decay under the 'step' scheduler")
    max_epochs: int = _setting(50, 'number of epochs to train')
    num_workers: int = _setting(
        4, 'dataloader worker processes; each holds its own copy of the training set in RAM')
    n_layers: int = _setting(2, 'graph layers in the model')
    clipnorm: float = _setting(1.0, 'gradient-norm clip; 0 disables clipping')
    batch_size: int = _setting(8, 'windows per batch')
    learning_rate: float = _setting(0.001, 'initial learning rate')
    patience: int = _setting(5, "epochs without improvement before 'reduce_on_plateau' decays")
    early_stopping_patience: int = _setting(
        10, 'epochs without improvement before stopping (with --enable-early-stopping)')
    enable_early_stopping: bool = _setting(False, 'stop when the stopping metric stops improving')
    log_and_save: bool = _setting(
        True, 'write checkpoints, history and TensorBoard logs; off writes nothing')
    class_weights: list[float] = _setting(
        [1, 10, 100], 'loss weight per class, in [different, same, mitosis] order')
    loss: str = _setting('wcce', f'one of {", ".join(LOSSES)}')
    stopping_metric: str = _setting(
        'loss', 'validation metric that selects the best epoch and drives early stopping; '
                'loss is minimized, every other metric maximized')
    gamma: float = _setting(1.0, 'focusing parameter of the focal loss modes')
    truncate_dataset: Optional[int] = _setting(None, 'use only the first N movies (for smoke tests)')
    data_precision: str = _setting('bfloat16', f'one of {", ".join(PRECISIONS)}')
    dropout: float = _setting(0, 'dropout rate in the model')
    crop_size: int = _setting(32, 'appearance crop size the model expects')
    decay: float = _setting(0.99, "learning-rate multiplier per epoch under the 'exp' scheduler")
    weight_decay: float = _setting(0.0, 'weight decay passed to the optimizer')
    max_checkpoints: Optional[int] = _setting(
        None, 'keep only the most recent N per-epoch checkpoints; default keeps every epoch')
    seed: Optional[int] = _setting(
        None, 'seed for every random stream the run draws on; a seed is drawn and recorded '
              'when none is given, so the run can still be repeated')

    def to_dict(self):
        """Every field, so the written record cannot omit a setting that acts on the run."""
        return dataclasses.asdict(self)


def _type_name(annotation):
    """A reader's name for a field's type: `str or None`, `list of float`, `int`."""
    args = [a for a in typing.get_args(annotation) if a is not type(None)]
    if typing.get_origin(annotation) is typing.Union:
        return f"{_type_name(args[0])} or None"
    if typing.get_origin(annotation) is list:
        return f"list of {_type_name(args[0])}"
    return getattr(annotation, "__name__", str(annotation))


def _settings_section(config_class):
    """numpy-style `Parameters` entries for every field, built from the fields' help text."""
    lines = ["Parameters", "----------"]
    for f in dataclasses.fields(config_class):
        help_text = f.metadata.get("help", "")
        help_text = help_text[:1].upper() + help_text[1:]
        if f.metadata.get("required"):
            lines.append(f"{f.name} : {_type_name(f.type)}")
            lines.append(f"    {help_text}.")
        else:
            default = f.default_factory() if f.default_factory is not dataclasses.MISSING else f.default
            lines.append(f"{f.name} : {_type_name(f.type)}, optional")
            lines.append(f"    {help_text}. Default is ``{default!r}``.")
    return "\n".join(lines)


_TRAINING_CONFIG_EXAMPLES = """Examples
--------
>>> from torch_tracking.training import TrainingConfig
>>> config = TrainingConfig(data_dir="data", max_epochs=1, device="cpu", num_workers=0)
>>> config.loss
'wcce'
>>> "seed" in config.to_dict()
True"""

# The docstring is normalized first (Python 3.13+ already strips its indentation at
# compile time, earlier versions do not), so the appended sections line up with it.
TrainingConfig.__doc__ = (
    inspect.cleandoc(TrainingConfig.__doc__)
    + "\n\n"
    + _settings_section(TrainingConfig)
    + "\n\n"
    + _TRAINING_CONFIG_EXAMPLES
    + "\n"
)


def validate_config(config):
    """Reject a bad configuration where it is given, naming the value and what is accepted."""
    check_choice('optimizer', config.optimizer, OPTIMIZERS)
    check_choice('scheduler', config.scheduler, SCHEDULERS)
    check_choice('loss', config.loss, LOSSES)
    check_choice('data_precision', config.data_precision, PRECISIONS)
    metric_direction(config.stopping_metric)
    if config.max_checkpoints is not None and config.max_checkpoints < 1:
        raise ValueError(f"max_checkpoints must be at least 1 or None, got {config.max_checkpoints}")


class Trainer:
    """Trains a tracking model and writes its checkpoints.

    Everything that varies between runs lives in `config`; the constructor takes the
    model, the two dataloaders and that one configuration object, and builds its own
    optimizer and learning-rate schedule from the configuration. Call :meth:`train` to
    run. :func:`run_training` does all of this from a configuration alone.

    When ``config.log_and_save`` is on, a run writes, beneath
    ``<config.checkpoint_dir>/<timestamp>/``: ``config.json``, one
    ``checkpoint_epoch_NNNN.pt`` per completed epoch, ``best_model.pt`` (a copy of the
    best epoch) and ``training_history.json``.

    Parameters
    ----------
    model : torch.nn.Module
        The model to train, a :class:`~torch_tracking.model.GNNTrackingModel`.
    train_loader : torch.utils.data.DataLoader
        The training dataloader.
    val_loader : torch.utils.data.DataLoader
        The validation dataloader.
    config : TrainingConfig
        The run's configuration. Its choices (optimizer, scheduler, loss, precision,
        stopping metric) are checked here, so a bad value fails at construction.

    Raises
    ------
    ValueError
        If the configuration names an optimizer, scheduler, loss, precision or stopping
        metric that does not exist.

    Examples
    --------
    >>> from torch_tracking.loader import create_trk_dataloaders
    >>> from torch_tracking.model import GNNTrackingModel
    >>> from torch_tracking.training import Trainer, TrainingConfig
    >>> config = TrainingConfig(
    ...     data_dir="data", max_epochs=1, device="cpu", num_workers=0, log_and_save=False,
    ... )
    >>> model = GNNTrackingModel(  # the architecture CellTracker loads
    ...     graph_layer="gat", data_format="channels_last", encoder_dim=64,
    ...     n_layers=config.n_layers, crop_size=config.crop_size, dropout=config.dropout,
    ... )
    >>> train_loader, val_loader, _ = create_trk_dataloaders(
    ...     train_path="data/train_proc.zarr", val_path="data/val_proc.zarr", num_workers=0,
    ... )
    >>> trainer = Trainer(model, train_loader, val_loader, config)
    >>> trainer.train()
    """
    def __init__(
        self,
        model: nn.Module,
        train_loader,
        val_loader,
        config: TrainingConfig
    ):
        validate_config(config)

        # A run with no seed still gets one, written to config.json below, so it can be
        # repeated afterwards. Seeding here (after the model was built by the caller) covers
        # the shuffle, dropout and augmentation streams; `run_training` seeds earlier still,
        # so that the model's initial weights are covered too.
        config.seed = resolve_seed(config.seed)
        seed_everything(config.seed)

        self.config = config
        self.model = model
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.optimizer = create_optimizer(self.model, config)
        self.scheduler = create_scheduler(self.optimizer, config)
        self.device = self.config.device
        self.max_epochs = self.config.max_epochs
        self.gradient_clip = self.config.clipnorm
        self.enable_early_stopping = self.config.enable_early_stopping
        self.early_stopping_patience = self.config.early_stopping_patience
        self.log_and_save = self.config.log_and_save
        self.loss = self.config.loss
        self.stopping_metric = self.config.stopping_metric
        self.max_checkpoints = self.config.max_checkpoints
        self.gamma = self.config.gamma
        self.metrics_tracker = MetricsTracker()
        curr_time = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
        self.class_weights = self.config.class_weights

        self.log_suffix = curr_time
        self.log_dir = Path(self.config.log_dir) / self.log_suffix
        self.checkpoint_dir = Path(self.config.checkpoint_dir) / self.log_suffix

        # The loss applies class weights in 'wcce' and 'focal_wcce' only.
        if self.loss in WEIGHTED_LOSSES:
            loss_weights = self.class_weights
        else:
            loss_weights = None
            if self.class_weights:
                print(f"Note: loss {self.loss!r} does not use class_weights; "
                      f"{self.class_weights} is recorded in the config but has no effect")
        self.loss_fn = TrackingLoss(loss=self.loss, gamma=self.gamma, class_weights=loss_weights)

        # Move to device
        self.model = self.model.to(self.device)
        self.loss_fn = self.loss_fn.to(self.device)

        # Mixed precision follows the configured device. Full precision turns autocasting
        # off rather than asking for an autocast dtype the accelerator runtime rejects.
        device_type = torch.device(self.device).type
        if self.config.data_precision == 'float32':
            self.autocast = torch.amp.autocast(device_type=device_type, enabled=False)
            self.scaler = torch.amp.GradScaler(device_type, enabled=False)
        else:
            dtype = {'bfloat16': torch.bfloat16, 'float16': torch.float16}[self.config.data_precision]
            self.autocast = torch.amp.autocast(device_type=device_type, dtype=dtype)
            self.scaler = torch.amp.GradScaler(device_type)

        # Setup directories and Tensorboard writer
        if self.log_and_save:
            self.writer = SummaryWriter(log_dir=str(self.log_dir))
            self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
            self.log_dir.mkdir(parents=True, exist_ok=True)

            with open(self.checkpoint_dir / "config.json", 'w') as f:
                json.dump(self.config.to_dict(), f, indent=4)

        else:
            self.writer = None

        # Which way is better is a property of the metric, not of each call site.
        self.metric_mode = metric_direction(self.stopping_metric)
        self.early_stopping = EarlyStopping(
            patience=self.early_stopping_patience,
            mode=self.metric_mode
        )

        # Tracking
        self.current_epoch = 0
        self.best_value = float('inf') if self.metric_mode == 'min' else float('-inf')
        self.best_epoch = None
        self.train_history = []
        self.val_history = []

    def _is_improvement(self, value):
        """Whether `value` beats the best stopping-metric value seen so far."""
        if self.metric_mode == 'min':
            return value < self.best_value
        return value > self.best_value

    def train_epoch(self) -> Dict[str, float]:
        """Train for one epoch."""
        self.model.train()

        # The norm of the gradient before clipping, one figure per batch that took a step.
        grad_norms = []
        clip_engaged = False

        pbar = tqdm(self.train_loader, desc=f'Epoch {self.current_epoch} [Train]', dynamic_ncols=True)

        for batch_idx, batch in enumerate(pbar):

            # Unpad and move batch to device
            appearances = batch['appearances'].to(self.device)
            morphologies = batch['morphologies'].to(self.device)
            centroids = batch['centroids'].to(self.device)
            adj_matrices = batch['adj_matrices'].to(self.device)
            labels = batch['labels'].to(self.device)

            # Forward pass
            self.optimizer.zero_grad()

            with self.autocast:

                # TrackingLoss takes the log of its input, so it is given probabilities.
                predictions = self.model.training_forward(
                    appearances, morphologies, centroids, adj_matrices,
                    return_logits=False
                )

                # Compute loss
                loss = self.loss_fn(predictions, labels)

            # Skip a batch whose loss is not finite *before* touching the gradient scaler.
            # Calling `unscale_` and then abandoning the batch would leave the scaler
            # mid-update, and the next batch would raise.
            if not torch.isfinite(loss):
                print(f"Non-finite loss ({loss.item()}) at epoch {self.current_epoch}, "
                      f"batch {batch_idx}; skipping batch "
                      f"(prediction range {predictions.min().item():.2e} to "
                      f"{predictions.max().item():.2e})")
                self.optimizer.zero_grad()
                continue

            # Backward pass
            self.scaler.scale(loss).backward()
            self.scaler.unscale_(self.optimizer) # Unscales the gradients in-place

            # Gradient clipping. The norm is measured whether or not clipping is on (an
            # infinite threshold measures and changes nothing), so a run's record says
            # whether the clip ever engaged.
            threshold = self.gradient_clip if self.gradient_clip > 0 else float('inf')
            grad_norm = torch.nn.utils.clip_grad_norm_(
                self.model.parameters(),
                threshold
            ).item()
            # A non-finite norm means the scaler is about to skip this step; it says
            # nothing about the size of a real gradient, so it is left out of the record.
            if math.isfinite(grad_norm):
                grad_norms.append(grad_norm)
                if grad_norm > threshold:
                    clip_engaged = True

            self.scaler.step(self.optimizer)
            self.scaler.update()

            # Update metrics
            with torch.no_grad():
                self.metrics_tracker.update(loss, predictions, labels)


            # Update progress bar
            current_metrics = self.metrics_tracker.get_metrics()
            pbar.set_postfix({
                'no_f1': f"{current_metrics['f1_class_0']:.4f}",
                'same_f1': f"{current_metrics['f1_class_1']:.4f}",
                'mit_f1': f"{current_metrics['f1_class_2']:.4f}",
                'loss': f"{current_metrics['loss']:.4f}"
            })

        metrics = self.metrics_tracker.get_metrics()

        self.metrics_tracker.reset()

        metrics['grad_norm'] = sum(grad_norms) / len(grad_norms) if grad_norms else float('nan')
        metrics['grad_norm_max'] = max(grad_norms) if grad_norms else float('nan')
        metrics['clip_engaged'] = clip_engaged

        return metrics

    @torch.no_grad()
    def validate(self) -> Dict[str, float]:
        """Validate on validation set.

        Runs under the same autocasting as `train_epoch`, so the two losses recorded for an
        epoch are computed at the same precision.
        """
        self.model.eval()

        pbar = tqdm(self.val_loader, desc=f'Epoch {self.current_epoch} [Val]', dynamic_ncols=True)

        for batch in pbar:

            # Move batch to device
            appearances = batch['appearances'].to(self.device)
            morphologies = batch['morphologies'].to(self.device)
            centroids = batch['centroids'].to(self.device)
            adj_matrices = batch['adj_matrices'].to(self.device)
            labels = batch['labels'].to(self.device)

            # Forward pass and loss, at the precision training uses
            with self.autocast:
                predictions = self.model.training_forward(
                    appearances, morphologies, centroids, adj_matrices,
                    return_logits=False
                )
                loss = self.loss_fn(predictions, labels)

            if torch.isnan(loss):
                continue


            # Update metrics
            self.metrics_tracker.update(loss, predictions, labels)

            # Update progress bar
            current_metrics = self.metrics_tracker.get_metrics()
            pbar.set_postfix({
                'no_f1': f"{current_metrics['f1_class_0']:.4f}",
                'same_f1': f"{current_metrics['f1_class_1']:.4f}",
                'mit_f1': f"{current_metrics['f1_class_2']:.4f}",
                'loss': f"{current_metrics['loss']:.4f}"
            })

        metrics = self.metrics_tracker.get_metrics()

        self.metrics_tracker.reset()

        return metrics

    def save_checkpoint(self, is_best=False):
        """Write the checkpoint for the epoch just completed; return its path.

        Every call writes `checkpoint_epoch_NNNN.pt`. When `is_best`, the same file is also
        copied to `best_model.pt`. Writes nothing when the run has `log_and_save` off.
        """
        if not self.log_and_save:
            return None

        checkpoint = {
            # Index of the last epoch that finished; a resumed run continues after it.
            'epoch': self.current_epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict() if self.scheduler is not None else None,
            'scaler_state_dict': self.scaler.state_dict(),
            'early_stopping_state': {
                'best_value': self.early_stopping.best_value,
                'counter': self.early_stopping.counter,
                'should_stop': self.early_stopping.should_stop,
            },
            'stopping_metric': self.stopping_metric,
            'best_metric': self.best_value,
            'best_epoch': self.best_epoch,
            'train_history': self.train_history,
            'val_history': self.val_history
        }

        checkpoint_path = self.checkpoint_dir / f'checkpoint_epoch_{self.current_epoch:04d}.pt'
        torch.save(checkpoint, checkpoint_path)

        if is_best:
            shutil.copyfile(checkpoint_path, self.checkpoint_dir / 'best_model.pt')
            print()
            print(f"    Saved best model ({self.stopping_metric}: {self.best_value:.4f})")

        self._prune_checkpoints()
        return checkpoint_path

    def _prune_checkpoints(self):
        """Apply the retention cap to per-epoch checkpoints; `best_model.pt` is never pruned."""
        if self.max_checkpoints is None:
            return
        numbered = []
        for path in self.checkpoint_dir.glob('checkpoint_epoch_*.pt'):
            match = _CHECKPOINT_PATTERN.search(path.name)
            if match:
                numbered.append((int(match.group(1)), path))
        numbered.sort()
        for _, old_checkpoint in numbered[:-self.max_checkpoints]:
            old_checkpoint.unlink()

    def load_checkpoint(self, checkpoint_path):
        """Restore a run from a checkpoint; `train()` then continues after its epoch."""
        checkpoint = torch.load(checkpoint_path, map_location=self.device)

        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])

        scheduler_state = checkpoint.get('scheduler_state_dict')
        if self.scheduler is not None and scheduler_state is not None:
            self.scheduler.load_state_dict(scheduler_state)
        elif self.scheduler is not None:
            print("Note: this checkpoint holds no scheduler state; the learning-rate "
                  "schedule restarts from the optimizer's current rate")
        if 'scaler_state_dict' in checkpoint:
            self.scaler.load_state_dict(checkpoint['scaler_state_dict'])

        stopping = checkpoint.get('early_stopping_state')
        if stopping is not None:
            self.early_stopping.best_value = stopping['best_value']
            self.early_stopping.counter = stopping['counter']
            self.early_stopping.should_stop = stopping['should_stop']

        # Older checkpoints name the best value `best_val_loss`.
        self.best_value = checkpoint.get('best_metric', checkpoint.get('best_val_loss'))
        self.best_epoch = checkpoint.get('best_epoch')
        self.train_history = checkpoint['train_history']
        self.val_history = checkpoint['val_history']

        # The saved epoch finished; continue with the one after it.
        self.current_epoch = checkpoint['epoch'] + 1

        print(f"Loaded checkpoint from epoch {checkpoint['epoch']}; resuming at epoch {self.current_epoch}")

    def train(self):
        print("="*70)
        print("Starting Training")
        print("="*70)
        print(f"Device: {self.device}")
        print(f"Max epochs: {self.max_epochs}")
        print(f"Train batches: {len(self.train_loader)}")
        print(f"Val batches: {len(self.val_loader)}")
        print(f"Model parameters: {sum(p.numel() for p in self.model.parameters()):,}")
        print("="*70)
        print()

        start_time = time.time()

        for epoch in range(self.current_epoch, self.max_epochs):

            self.current_epoch = epoch
            epoch_start = time.time()

            # Train
            train_metrics = self.train_epoch()
            self.train_history.append(train_metrics)

            # Validate
            val_metrics = self.validate()
            self.val_history.append(val_metrics)

            # Update learning rate
            if self.scheduler is not None:
                if isinstance(self.scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
                    self.scheduler.step(val_metrics[self.stopping_metric])
                else:
                    self.scheduler.step()

            current_lr = self.optimizer.param_groups[0]['lr']

            metric_value = val_metrics[self.stopping_metric]
            is_best = self._is_improvement(metric_value)
            if is_best:
                self.best_value = metric_value
                self.best_epoch = epoch

            # Decided before saving, so the checkpoint holds the state after this epoch.
            should_stop = self.enable_early_stopping and self.early_stopping(metric_value)

            # Every epoch leaves a checkpoint; the best one is also copied to best_model.pt.
            self.save_checkpoint(is_best=is_best)

            if self.writer is not None:
            # Log to tensorboard
                for k, v in train_metrics.items():
                    self.writer.add_scalar(f'train/{k}', v, epoch)
                for k, v in val_metrics.items():
                    self.writer.add_scalar(f'val/{k}', v, epoch)

            # Print epoch summary
            epoch_time = time.time() - epoch_start
            print(f"\nEpoch {epoch} Summary ({epoch_time:.1f}s):")
            print(f"  Train - Loss: {train_metrics['loss']:.4f}, Acc: {train_metrics['accuracy']:.4f}")
            print(f"  Val   - Loss: {val_metrics['loss']:.4f}, Acc: {val_metrics['accuracy']:.4f}")
            print(f"  LR: {current_lr:.6f}")

            if should_stop:
                print(f"\n⚠️  Early stopping triggered at epoch {epoch}")
                break

            print()

        total_time = time.time() - start_time
        print("="*70)
        print(f"Training completed in {total_time/3600:.2f} hours")
        print(f"Best validation {self.stopping_metric}: {self.best_value:.4f}")
        print("="*70)

        if self.writer is not None:
            self.writer.close()

        # Save final training history
        if self.log_and_save:
            history_path = self.checkpoint_dir / 'training_history.json'
            with open(history_path, 'w') as f:
                json.dump({
                    'train': self.train_history,
                    'val': self.val_history,
                    'stopping_metric': self.stopping_metric,
                    'best_epoch': self.best_epoch,
                    'best_value': self.best_value,
                }, f, indent=2)


def build_model(config):
    """The model a run trains. The architecture is fixed to what `CellTracker` loads."""
    return GNNTrackingModel(
        graph_layer='gat',
        data_format='channels_last',
        encoder_dim=64,
        n_layers=config.n_layers,
        crop_size=config.crop_size,
        dropout=config.dropout
    )


def run_training(config):
    """Build the model and dataloaders a configuration describes, train, and return the Trainer.

    This is what ``torch-tracking-train`` runs. The model has the architecture
    :class:`~torch_tracking.tracker.CellTracker` loads, so the resulting
    ``best_model.pt`` can be passed to ``CellTracker(checkpoint_path=...)``. The run is
    seeded before the model is built, so a recorded ``seed`` repeats it exactly on CPU.

    Parameters
    ----------
    config : TrainingConfig
        The run's configuration. ``config.data_dir`` must name a directory holding
        ``train_proc.zarr`` and ``val_proc.zarr``. If ``config.seed`` is None, a seed is
        drawn and written back to it.

    Returns
    -------
    Trainer
        The trainer after training, holding the trained model and the run's history.

    Raises
    ------
    ValueError
        If ``config.data_dir`` is not set, or the configuration names a choice that does
        not exist.

    Examples
    --------
    >>> from torch_tracking.training import TrainingConfig, run_training
    >>> config = TrainingConfig(
    ...     data_dir="data", max_epochs=1, device="cpu", num_workers=0, log_and_save=False,
    ... )
    >>> trainer = run_training(config)
    """
    if config.data_dir is None:
        raise ValueError("config.data_dir is required: the directory holding "
                         "train_proc.zarr and val_proc.zarr")
    data_dir = Path(config.data_dir).expanduser()

    # Seed before the model is built, so its initial weights are covered as well.
    config.seed = resolve_seed(config.seed)
    seed_everything(config.seed)

    model = build_model(config)

    train_loader, val_loader, _ = create_trk_dataloaders(
        train_path=data_dir / 'train_proc.zarr',
        val_path=data_dir / 'val_proc.zarr',
        batch_size=config.batch_size,
        distance_threshold=DISTANCE_THRESHOLD,
        num_workers=config.num_workers,
        truncate_dataset=config.truncate_dataset,
    )

    trainer = Trainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        config=config
    )
    trainer.train()
    return trainer


def _argument_options(annotation):
    """argparse keyword arguments for a configuration field of the given type."""
    origin = typing.get_origin(annotation)
    if annotation is bool:
        return {'action': argparse.BooleanOptionalAction}
    if origin is list:
        return {'type': typing.get_args(annotation)[0], 'nargs': '+'}
    if origin is typing.Union:
        inner = [a for a in typing.get_args(annotation) if a is not type(None)]
        return {'type': inner[0]}
    return {'type': annotation}


def build_parser():
    """A parser with one flag per `TrainingConfig` field, generated from the fields.

    Generating the flags from the dataclass is what keeps the two in step: a new field gets
    a flag with no further edit. Unset flags are left out of the namespace so the dataclass
    stays the only place defaults are written.
    """
    parser = argparse.ArgumentParser(
        prog='torch-tracking-train',
        description=__doc__.strip().split('\n')[0],
    )
    hints = typing.get_type_hints(TrainingConfig)
    for f in dataclasses.fields(TrainingConfig):
        default = f.default_factory() if f.default_factory is not dataclasses.MISSING else f.default
        parser.add_argument(
            '--' + f.name.replace('_', '-'),
            dest=f.name,
            default=argparse.SUPPRESS,
            required=f.metadata.get('required', False),
            help=f"{f.metadata.get('help', '')} (default: {default})",
            **_argument_options(hints[f.name]),
        )
    return parser


def config_from_args(argv=None):
    """Parse command-line arguments into a `TrainingConfig`."""
    return TrainingConfig(**vars(build_parser().parse_args(argv)))


def main(argv=None):
    """Command-line entry point; returns the process exit status."""
    run_training(config_from_args(argv))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
