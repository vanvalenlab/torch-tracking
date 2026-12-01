# Accuracy

This page records how accurately this package tracks, compared with the TensorFlow
reference implementation it replaces. The full record (the checkpoint, its training
settings, the environment, and how to reproduce every figure) is
[metrics/PROVENANCE.md][provenance]. How the metrics are defined and pooled is described
in {doc}`evaluation`.

## Against the reference

Both rows are the `test` split of DynamicNuclearNet-tracking (12 movies, 178 divisions),
tracked from **ground-truth masks**, and pooled across movies.

| | Division F1 | Association accuracy | Target effectiveness | Divisions (correct / mismatched / false positive / missed) |
| --- | --- | --- | --- | --- |
| torch-tracking | 0.9157 | 0.9940 | 0.9950 | 163 / 8 / 7 / 7 |
| `Caliban - GT` reference | 0.9146 | 0.9781 | 0.9787 | 166 / 4 / 15 / 8 |

Association accuracy and target effectiveness are above the reference by about 0.016.
The division F1 margin is a single event, smaller than the noise described below, and
should be read as "no worse than the reference", not "better".

The torch-tracking figures come from one seeded training run, the checkpoint whose
SHA-256 is recorded in [PROVENANCE.md][provenance]. The run-to-run spread of division F1
in this project is about 0.027, and the sampling standard error on 178 divisions is about
0.016, so differences in division F1 smaller than that should not be read as meaningful.
Association accuracy and target effectiveness are the robust figures.

## What these figures do and do not tell you

**They assume perfect masks.** Both rows were tracked from hand-corrected ground-truth
masks, so they measure tracking alone. If your masks come from a segmentation model (any
model: DynamicNuclearNet, Cellpose, Mesmer, or your own), segmentation errors add to
tracking errors, and you should expect lower accuracy than these figures.

**The reference is the `Caliban - GT` row only.** The reference benchmarks also contain a
`Caliban - Caliban` row, measured on masks from the DynamicNuclearNet segmentation model.
This package does not include that model and takes masks from you, so that row mixes in
segmentation error from a model outside this package, and is not a fair comparison. It is
not quoted here.

**They describe this dataset.** The movies are of the cell lines, imaging intervals and
resolutions listed under
[What the model was trained on](how_it_works.md#what-the-model-was-trained-on). Data far
from these may track less well.

[provenance]: https://github.com/vanvalenlab/torch-tracking/blob/main/metrics/PROVENANCE.md
