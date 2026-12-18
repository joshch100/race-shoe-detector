# data/

Everything in this folder stays out of git (see .gitignore).

- `raw/`     race video you have permission to use, or your own test footage
- `frames/`  output of `python -m shoedet.extract`
- `crops/`   output of `python -m shoedet.crops`
- `splits/`  output of `python -m shoedet.split` (RF-DETR folder layout)

Race footage belongs to the race and its broadcaster. Don't commit it, and don't
publish frames, crops or labels made from it unless the race says that's OK.
