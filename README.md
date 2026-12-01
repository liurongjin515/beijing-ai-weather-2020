# Error Structure and Bias Correction of AI Weather Models at City Scale: Beijing 2020

Code and data-processing pipeline for a study evaluating two data-driven weather models
(GraphCast, Pangu-Weather) against a physics-based operational model (ECMWF IFS HRES) at
a single city grid point, and testing whether post-hoc bias correction can recover the
remaining error.

## What this repository contains

| Path | Purpose |
|---|---|
| `src/download_wb2.py` | Downloads forecast and reanalysis fields from WeatherBench 2, extracts the Beijing grid point and a Beijing-Tianjin-Hebei box |
| `src/analyze.py` | Aligns forecasts with ERA5 truth, computes RMSE / MAE / ME, fits three bias-correction models |
| `src/make_figures.py` | Produces all six figures |
| `src/build_docx.py` | Compiles the manuscript into a Word document |
| `results/` | Metric tables written by `analyze.py` |
| `figures/` | Figure outputs written by `make_figures.py` |
| `data/processed/` | Compact extracted arrays (NPZ), about 58 MB |

## Data sources

All fields come from the public **WeatherBench 2** bucket (`gs://weatherbench2`, read
here over HTTPS):

- Reanalysis truth: `datasets/era5/1959-2023_01_10-wb13-6h-1440x721_with_derived_variables.zarr`
- GraphCast: `datasets/graphcast/2020/date_range_2019-11-16_2021-02-01_12_hours.zarr`
- Pangu-Weather: `datasets/pangu/2018-2022_0012_0p25.zarr`
- IFS HRES: `datasets/hres/2016-2022-0012-1440x721.zarr`

Model weights are not redistributed here and are not needed, because WeatherBench 2
already hosts the precomputed forecasts. See the upstream projects for the models
themselves: [GraphCast](https://github.com/google-deepmind/graphcast) and
[Pangu-Weather](https://github.com/198808xc/Pangu-Weather).

## Sampling protocol

Because each Zarr chunk is one full global field (about 2.3 MB), a full-range download is
impractical. The pipeline uses stratified sampling:

- 6 days per month (3rd, 8th, 13th, 18th, 23rd, 28th), two years (2019, 2020)
- One initialisation per day, 00 UTC
- Lead times 24, 48, 72, 96, 120 h
- Variables: 2 m temperature, 10 m u and v wind components

Only the target grid point and a 41 x 61 regional box are retained; everything else is
discarded after extraction.

## Important implementation detail

**Latitude orientation differs between datasets.** GraphCast and IFS HRES store latitude
ascending (-90 to 90), while Pangu-Weather and ERA5 store it descending (90 to -90).
Using a single index for all datasets silently selects 39.75S instead of 39.75N. The
downloader locates the grid point separately for each dataset, and regional fields are
flipped before spatial comparison.

## Reproduction

```bash
python -m venv .venv
.venv\Scripts\activate            # Windows
pip install -r requirements.txt

python src/download_wb2.py        # about 15 GB transfer, 40 min at 6 MB/s
python src/analyze.py             # writes results/*.csv
python src/make_figures.py        # writes figures/*.png
python src/build_docx.py          # compiles the manuscript
```

The downloader skips datasets whose NPZ output already exists, so it can be resumed after
an interruption.

## Method summary

1. Align each forecast to ERA5 at `initialisation + lead time`, keeping only timestamps
   available for all three models (404 common times).
2. Compute RMSE, MAE, mean error (ME) and Pearson r by lead time and by season.
3. Fit three bias-correction models - linear regression, quantile mapping, gradient
   boosting - with season-stratified 70/30 splits repeated 20 times.

A purely chronological train/test split (for example first half of the year versus second
half) places training and test data in different seasons and makes every correction method
look harmful. That is a design artefact, not a property of the methods; the
season-stratified protocol avoids it.

## Key results

| Lead time | GraphCast | Pangu-Weather | IFS HRES |
|---|---|---|---|
| 24 h | 0.89 | 1.13 | 1.31 |
| 48 h | 1.00 | 1.27 | 1.40 |
| 72 h | 1.25 | 1.42 | 1.47 |
| 96 h | 1.23 | 1.71 | 1.91 |
| 120 h | 1.59 | 2.20 | 1.96 |

RMSE of 2 m temperature in degrees Celsius. GraphCast is best at every lead time.

Bias-correction gains depend on how much of the error is systematic, not on model
complexity: linear regression recovers 10.6 percent of the error for Pangu-Weather
temperature (warm bias up to +1.32 C at 120 h) and 27.6 percent for IFS HRES wind speed
(bias about +0.5 m/s), but under 1 percent for GraphCast, whose biases are already close
to zero. A gradient-boosted model with 81 samples per lead time overfits and degrades
temperature error by 20.3 percent.

## Citation

Lam, R. et al. (2023). Learning skillful medium-range global weather forecasting.
*Science*, 382, 1416-1421.

Bi, K. et al. (2023). Accurate medium-range global weather forecasting with 3D neural
networks. *Nature*, 619, 533-538.

## License

Code: MIT. Data: subject to the WeatherBench 2 and ERA5 terms of use.
