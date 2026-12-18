# notebooks/

Exploration only: viewing frames, checking labels, charting results.

All core code (data prep, auto-labeling, training, inference) lives in Python
modules under `src/shoedet/`, with tests in `tests/` and CLI entry points
(`python -m shoedet.<module>`). Notebooks import from the package and never
copy code out of it. If a notebook cell grows into something worth keeping,
move it into a module, add a test, and import it back.

Notebooks are committed without outputs. Anything built from race footage
stays under `data/`, which is gitignored.

## Run

```bash
pip install -e ".[notebooks]"
jupyter lab notebooks/
```

- `01_frames_and_boxes.ipynb`: builds the synthetic clip, samples frames, draws boxes.
