API reference
=============

The promised public API of the ``torch_tracking`` package. Everything listed here is
documented in full and its examples are tested. Anything not listed is internal and may
change without notice.

Tracking
--------

.. currentmodule:: torch_tracking.tracker

.. autosummary::
   :template: autosummary/class.rst
   :toctree: _generated/

   CellTracker

.. currentmodule:: torch_tracking.example_data

.. autosummary::
   :toctree: _generated/

   load_example_movie

Data
----

.. currentmodule:: torch_tracking.preprocess

.. autosummary::
   :toctree: _generated/

   convert_trk_to_zarr

.. currentmodule:: torch_tracking.loader

.. autosummary::
   :toctree: _generated/

   create_trk_dataloaders

.. autosummary::
   :template: autosummary/class.rst
   :toctree: _generated/

   TrkDataset

Training
--------

.. currentmodule:: torch_tracking.training

.. autosummary::
   :template: autosummary/class.rst
   :toctree: _generated/

   TrainingConfig
   Trainer

.. autosummary::
   :toctree: _generated/

   run_training

Evaluation
----------

.. currentmodule:: torch_tracking.eval

.. autosummary::
   :toctree: _generated/

   evaluate
   pooled_metrics
   create_timelapse_gif

.. autosummary::
   :template: autosummary/class.rst
   :toctree: _generated/

   EvaluationResult

.. currentmodule:: torch_tracking.eval_sweep

.. autosummary::
   :toctree: _generated/

   sweep

.. currentmodule:: torch_tracking.metrics

.. autosummary::
   :template: autosummary/class.rst
   :toctree: _generated/

   TrackingMetrics

Model
-----

.. currentmodule:: torch_tracking.model

.. autosummary::
   :template: autosummary/class.rst
   :toctree: _generated/

   GNNTrackingModel
