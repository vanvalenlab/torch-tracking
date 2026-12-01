# Testing and building the docs

## Running the tests

The test suite is split into four layers by what each one needs in order to run. The
first three need nothing beyond the repository and run on the CPU:

```bash
pip install -e '.[test]'
pytest -m "l0 or l1 or l2"     # pure functions, model structure, end-to-end on a synthetic movie
pytest -m l3                   # accuracy checks; skipped unless TORCH_TRACKING_WEIGHTS and the dataset are available
```

| Layer | Marker | Needs |
| --- | --- | --- |
| L0, pure functions | `l0` | Nothing |
| L1, model structure | `l1` | `torch` only |
| L2, end to end | `l2` | Nothing beyond the repository |
| L3, accuracy | `l3` | A trained checkpoint (`TORCH_TRACKING_WEIGHTS`) **and** DynamicNuclearNet-tracking |

The end-to-end layer tracks the synthetic movie that {func}`~torch_tracking.example_data.load_example_movie`
also returns, with a committed checkpoint of untrained, randomly initialized weights. It
checks that the tracking path runs and is deterministic. It says nothing about accuracy,
which is the L3 layer's job.

[tests/README.md][tests-readme] explains what each layer covers, which layers continuous
integration runs, and how to regenerate the fixtures.

## Building this site

The site lives in `doc/` and is built with Sphinx. There are two builds.

**The credential-free check** builds every page with the tutorial's code switched off. It
needs no token and no data, and is part of the L2 layer:

```bash
pytest tests/test_l2_docs_build.py
```

It fails on any warning (a broken link, a page missing from the contents, a reference to
an object that does not exist), so a mistake is caught before the site is published.

**The full build** also runs the {doc}`tutorial`, which tracks the example movie with the
published weights, so it needs a HuggingFace read token (see {doc}`model_access`):

```bash
export HF_TOKEN="<your-token-here>"
make -C doc html               # output in doc/_build/html
```

Without a token, the tutorial stops at its first cell with a message naming the missing
token, and the build fails rather than publish a tutorial without its output. Warnings
fail this build too. The tutorial runs on the CPU and takes well under a minute; its
outputs are cached, so a rebuild reruns it only when the tutorial changes.

## Keeping the docs in step with the code

Several tests check the documentation against the code it describes, so drift fails a
test rather than reaching readers:

- every object on the {doc}`api_reference` has a numpy-style docstring that describes
  exactly the parameters it accepts, and an example that runs
- the API reference lists exactly the promised public API: an object missing from it, or
  listed without being promised, fails a test
- the defaults stated in docstrings match the code
- the checkpoint contents listed on {doc}`training` match what the trainer writes
- the figures on {doc}`accuracy` match `metrics/PROVENANCE.md`

Each fact is stated in one place. Parameter lists and defaults live in docstrings, shown
on the {doc}`api_reference`, and the guide pages link to them rather than repeat them.
When you change a parameter, change its docstring; nothing else needs editing.

[tests-readme]: https://github.com/vanvalenlab/torch-tracking/blob/main/tests/README.md
