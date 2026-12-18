# notebooks/

Exploration only: viewing frames, checking labels, charting results.

All core code (data prep, auto-labeling, training, inference) lives in Python
modules under `src/shoedet/`, with tests in `tests/` and CLI entry points
(`python -m shoedet.<module>`). Notebooks import from the package and never
copy code out of it. If a notebook cell grows into something worth keeping,
move it into a module, add a test, and import it back.

Notebooks are committed without outputs. Anything built from race footage
stays under `data/`, which is gitignored.

The exceptions are `02_cim_results_eda.ipynb` and `03_catalog_and_photos_eda.ipynb`,
committed with their outputs so they can be read on GitHub (the results file and
the photos aren't in the repo). Their outputs were
checked before committing: aggregates only, groups under 10 shown as "<10", no
single-runner figures. Re-check by hand before committing any new outputs.

## Run

```bash
pip install -e ".[notebooks]"
jupyter lab notebooks/
```

- `01_frames_and_boxes.ipynb`: builds the synthetic clip, samples frames, draws boxes.
- `02_cim_results_eda.ipynb`: what the CIM 2026 results say before any footage: data quality, crowding at the line, linking by time, publishable groups, Boston and Olympic Trials qualifier chasing, age and gender. Needs `data/cim2026/results.csv` (from `python -m shoedet.results`).
- `03_catalog_and_photos_eda.ipynb`: the shoe catalog by brand and category, and the openly licensed race photos: licenses, age of the photos, shoes per photo and shoe size. Needs `data/muse/` (photos, credits and detector drafts; not in the repo).
