# Handoff

Everything is merged into `main`: cleaning, labeled windows, features, and models. Everyone shares the report and the presentation.

## Run

From the repo root:

```bash
python3 tests/test_cleaning.py
python -m pip install -r requirements.txt
python tests/test_pipeline.py
python tests/test_labeled_windows.py
python scripts/build_clean_windows.py --data-dir /path/to/South_African_Real_Acoustics
python scripts/make_cleaning_tables.py --data-dir /path/to/South_African_Real_Acoustics
python scripts/build_labeled_windows.py
python scripts/train_models.py
python tests/test_models.py
```

The other files in `tests/` run the same way. The scripts need the unzipped South African recordings, which stay outside git. Open `notebooks/labeled_window_demo.ipynb` from the repo root or from `notebooks/`.

## Data contract

- One window is a NumPy array of shape `(15, 25)`: 15 minute positions by 25 third-octave bands.
- A table of windows is `(n, 15, 25)`. `windows_from_frame` builds that from a test-style table.
- Flat rows match `Test.csv`: `ID` plus 375 columns named `m01_TOL_31.6` through `m15_TOL_7943.3`.
- Within each minute, columns run from low frequency to high frequency.
- Stored values are decibel band levels. A blank cell is missing, so it stays `NaN`. It is not silence and it is not zero energy.
- Add energy only after `db_to_linear`. The conversion is `10 ** (dB / 10)`. Convert back with `linear_to_db`.
- `minute_band_power` turns one audio channel into minute-by-band linear power, shape `(minutes, 25)`. A band that reaches past the Nyquist rate stays NaN. A trailing partial minute is dropped. Keep VTUAD files out of git.
- `passage_pattern` keeps the 15 minutes around the loudest minute. Its finite cells sum to 1, and the returned minute number is the closest approach inside that span.
- `mix_pattern` adds that pattern times `added_energy` in linear power. A missing background cell stays missing, and passage energy on that cell is left out of both sums.
- `vessel_share` is the training label `share_added_vessel`. It is the sum of added linear energy divided by the sum of mixture linear energy, over the same observed minute-band cells. A missing minute drops out of both sums. Call `vessel_share` again after `mask_random_minutes`.
- Build training backgrounds from the South African site files. `Test.csv` is for final predictions and for checking the 375-column layout. Fit scalers, PCA, k-means, and models on training rows.

## VTUAD

One check used fishing clip `40.wav` from `vtuad_wav_fishing.zip` in VTUAD version v1.3.3, [10.5281/zenodo.23773305](https://doi.org/10.5281/zenodo.23773305), licence CC BY 4.0. The recordings come from Ocean Networks Canada, also CC BY 4.0. On that clip `passage_pattern` returned shape `(15, 25)`, closest minute 13, and the finite cells summed to 1. Download the wav outside this repo and do not commit it.

## Owners

| Person | Module | What to implement |
| --- | --- | --- |
| Joshua Lee | `units.py`, `windows.py`, then `passage.py`, `mixing.py`, `pipeline.py` | Band-level conversion, window shape, VTUAD conversion, vessel mixing, and a single entry point |
| Pragya Maruwada | `cleaning.py` | Drop bad rows, cut 15-minute background windows, Spark summaries, EDA |
| Madeleine Willson | `features.py` | Per-band statistics, broadband level, PCA, k-means, nearest-neighbor background estimate |
| Levi Glaser | `models.py` | Ridge, tree, forest, boosting, site-held-out cross-validation, leaderboard log |

Call these functions rather than reaching into another person's file:

- Pragya's clean windows use the same column names as `Test.csv`, plus a site id.
- `scripts/build_clean_windows.py` writes `data/clean_windows.parquet`. `scripts/build_labeled_windows.py` reads that file and writes `data/labeled_windows.npz`. Both files stay out of git. Run them locally on the unzipped South African recordings.
- The `.npz` file holds `mixtures` of shape `(n, 15, 25)`, `shares` of shape `(n,)`, and `site_ids` of shape `(n,)`, in the same row order. It also holds `closest_minutes`, `added_energies`, `seeds`, and `n_drops`, one value per window. The fallback passage is used. Each window gets its own ship peak, its own loudness, and either no hidden minute or one hidden minute. The hidden minute is drawn in the script. It is not copied from which minute `Test.csv` leaves blank.
- `build_labeled_windows` is the function behind that file. It returns mixtures of shape `(n, 15, 25)`, `share_added_vessel` of shape `(n,)`, and one metadata dict per window (`seed`, closest minute, dropped minutes). Pass a stack of patterns for recordings. Leave patterns out for the fallback envelope and ship spectrum.
- `window_features(mixtures)` returns `(n, 79)`, names in `FEATURE_NAMES`. Stateless, so compute once. Also works on `Test.csv`.
- `FittedFeatures` (PCA, k-means) and `BackgroundNeighbors` (expected and excess broadband peak) are fit/transform classes. Fit both inside each fold. `BackgroundNeighbors` fits on the matching rows of `clean_windows.parquet` and takes `site_ids` in `transform` (leave it out for `Test.csv`).
- The broadband peak is non-linear with the share, so tree models should beat ridge.
- `scripts/train_models.py` reads `data/labeled_windows.npz` and `data/clean_windows.parquet`. Both must come from the same build, in the same row order. It writes the score tables under `reports/`, `submissions/submission_<model>.csv`, and one line in `submissions/leaderboard_log.csv`.
- `fit_site_held_out(features, shares, site_ids, windows=mixtures, backgrounds=backgrounds)` holds out one site at a time. It fits ridge, a tree, a forest, and boosting on the other sites, with `FittedFeatures` and `BackgroundNeighbors` fit inside each fold. It returns the score table, the error per site, one held-out prediction per window, and a final fit on all sites.
- Every training row is used by default. `--max-per-site N` caps each training site, and scored worse in `notebooks/models.ipynb`. Every row of the held-out site is always scored.
- `predict_share(result, window_features(windows), windows)` scores new windows such as `Test.csv`. `make_submission` writes the Zindi file. `log_submission` adds a line to the leaderboard log. Fill in `public_score` by hand once Zindi shows it.
- Scores in `reports/` are on our own mixtures. They are not leaderboard scores.

`score_added_vessel` is Levi's diagnostic column. Its leaderboard weight is zero. It is set to the predicted share. Offline, its ROC-AUC compares each held-out mixture with its own background.

## Notebooks

Keep each function in its module under `src/uvnc/`. The notebook imports that function and holds the plots and trial runs.

- Pragya: `notebooks/cleaning_eda.ipynb`
- Madeleine: `notebooks/features.ipynb`
- Levi: `notebooks/models.ipynb`

Joshua's walkthrough stays `notebooks/labeled_window_demo.ipynb`.
