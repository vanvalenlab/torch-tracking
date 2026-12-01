# Installation

Install from the repository:

```bash
git clone https://github.com/vanvalenlab/torch-tracking.git
cd torch-tracking
pip install .
pip install -r requirements.txt
```

To use the published model weights you also need a HuggingFace read token. See
{doc}`model_access` for how to get one and for the license terms that govern the weights.

```{note}
A GPU makes tracking faster but is never required: the tracker runs on the CPU by default.

If you plan to use a GPU, the PyTorch version installed must be compatible with the CUDA
version on your GPUs. If you have problems, check
[PyTorch's previous-versions page](https://pytorch.org/get-started/previous-versions/) for
the PyTorch release that matches your system's CUDA version, and `pip install` that
release.
```

## Optional extras

The test suite and the documentation build have their own dependencies:

```bash
pip install -e '.[test]'   # pytest, and the documentation tooling the tests build with
pip install -e '.[docs]'   # only the documentation tooling
```

See {doc}`testing` for running the tests and building this site.
