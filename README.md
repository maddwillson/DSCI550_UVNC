# DSCI550_UVNC

DSCI 550 group project for the [French Embassy Underwater Vessel Noise Challenge](http://zindi.world/competitions/french-embassy-underwater-vessel-noise-challenge) on Zindi.

The task is to predict `share_added_vessel`, the fraction of the energy in a 15-minute underwater recording window that comes from a vessel. The South African recordings have no ship labels, so we build labels by mixing a known ship passage into real background windows, then train models that are tested on whole recording sites they did not see during training.

Best model: gradient boosting, 0.906 cross-validated score (1 minus RMSE) on our own mixtures. This is not a public leaderboard score.

## Pipeline

1. `scripts/build_clean_windows.py` cleans the site recordings into 15-minute background windows (Pragya).
   `scripts/make_cleaning_tables.py` builds the two cleaning tables used in the paper from the same raw files.
2. `scripts/build_labeled_windows.py` mixes in a vessel passage and computes the label (Joshua).
3. `src/uvnc/features.py` builds 90 features per window (Madeleine).
4. `scripts/train_models.py` fits ridge, tree, forest, and boosting with one site held out at a time, and writes the scores and submission (Levi).

## Run

```bash
python -m pip install -r requirements.txt
python -m pytest tests
python scripts/build_clean_windows.py --data-dir /path/to/South_African_Real_Acoustics
python scripts/make_cleaning_tables.py --data-dir /path/to/South_African_Real_Acoustics
python scripts/build_labeled_windows.py
python scripts/train_models.py
```

The South African recordings and the generated `data/` files are not in the repo. Notebooks are in `notebooks/`, scores are in `reports/`, and the submission is in `submissions/`. Details on the data contract and function names are in [HANDOFF.md](HANDOFF.md).