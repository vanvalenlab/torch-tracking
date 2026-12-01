# torch-tracking documentation

```{toctree}
---
hidden: true
caption: Getting started
---
install
model_access
tutorial
```

```{toctree}
---
hidden: true
caption: User guide
---
how_it_works
tracking
data_formats
training
evaluation
accuracy
```

```{toctree}
---
hidden: true
caption: Reference
---
api_reference
```

```{toctree}
---
hidden: true
caption: For developers
---
internals
testing
```

Welcome to the `torch-tracking` documentation!

`torch-tracking` is a deep-learning library for tracking cells in live-cell time-lapse
images. Given a movie of fluorescent nuclei and a segmentation mask for each frame, it
follows each nucleus from frame to frame, detects cell divisions, and returns tracked
masks and a lineage: which cell came from which.

```{note}
This package is a PyTorch reimplementation of the [`deepcell-tracking`][dc-tracking]
library from the TensorFlow-based [`deepcell-tf`][dc-tf] package.

[`deepcell-tf`][dc-tf] is no longer maintained - users are encouraged to use this package instead.
```

```{note}
This package performs **tracking only** - you supply the segmentation masks. It is the
tracking half of the Caliban pipeline; the DynamicNuclearNet segmentation model is not
included here.

See [metrics/PROVENANCE.md][provenance] for how its accuracy compares to the TensorFlow
reference implementation.
```

## Where to start

- New here? {doc}`install`, get access to the weights ({doc}`model_access`), then work
  through the {doc}`tutorial`.
- Want to know what the model is doing? Read {doc}`how_it_works`.
- Looking for a function's arguments? See the {doc}`api_reference`.

[dc-tracking]: https://github.com/vanvalenlab/deepcell-tracking
[dc-tf]: https://github.com/vanvalenlab/deepcell-tf
[provenance]: https://github.com/vanvalenlab/torch-tracking/blob/main/metrics/PROVENANCE.md
