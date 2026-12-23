# When Do Additional Observations Improve Air Quality Forecasts?

## Reproduce the results

Run from the repository root in a Python 3.12 environment.

```sh
python -m pip install -r requirements.txt
python reproduce.py
```

The offline check verifies all 32 tables in `results/` on a CPU. The scripts use study outputs in `inputs/`, including prediction errors, sample indices, coverage masks and grouped statistics.

| Paper | Results |
| --- | --- |
| Section 5 | [Local coverage and predictor rankings](results/coverage/) |
| Section 6 | [Observation timing and history windows](results/timing/) |
| Section 7.1–7.2 and Appendix C | [Neighboring and restored local readings](results/sources/) |
| Section 7.3 | [Pollutant comparisons](results/pollutants/) |
| Section 8.2 | [Ozone and daylight](results/daylight/) |

In [EEA_margin_changes.csv](results/coverage/EEA_margin_changes.csv), the change is the CatBoost minus TabPFN error gap at zero support minus the same gap in the natural sample.

In [source_errors.csv](results/sources/source_errors.csv), `F` and `O` identify local histories whose latest reading is current or six hours old. The suffixes `0`, `S` and `T` denote no addition, six neighboring readings and six restored local readings. Positive gains indicate lower mean absolute error. For Section 3.4, `gF` and `gO` are the neighbor gains at ages 0 and 6 hours. Restoration in `OT` moves the latest local reading from six hours old to one hour old. The combined change uses `O0`, `OS` and `OT`, with gains `gO` and `rO`.

The `config` column and `--config` accept `A` (24 hours), `B` (168 hours with the first 144 masked) and `C` (168 hours with earlier local readings retained). The masked comparison uses five inputs and omits `OT`.

## Monitoring data

For experiments, download the hourly observations directly from the providers. The [source list](experiments/sources.csv) records the URLs, retrieval dates and file sizes.

- [US EPA AirData](https://aqs.epa.gov/aqsweb/airdata/download_files.html). The 30 AQS hourly files are [in the public domain](https://www.epa.gov/outdoor-air-quality-data/do-i-need-request-permission-use-monitoring-data-and-graphics-airdata).
- [Air Quality Download Service](https://www.eea.europa.eu/en/datahub/datahubitem-view/778ef9f5-6293-4846-badd-56a29c70880d), © European Environment Agency (EEA), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). We selected 396 verified series (E1a), filtered readings and harmonized times and units.
- [Air Quality e-Reporting metadata, data flow D](https://www.eea.europa.eu/en/datahub/datahubitem-view/3b390c9c-f321-490a-b25a-ae93b2ed80c1), © European Commission, via the EEA, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). We matched stations to sampling points and selected coordinates and monitoring periods for [admission.json](experiments/admission.json).

## Run a forecast from raw data

Row 3605 of [runs.csv](experiments/runs.csv) fits CatBoost on a CPU for a 12-hour EPA carbon monoxide forecast. Rows are numbered from 1 after the header. This example downloads five files (about 70 MB).

```sh
python -m pip install catboost==1.2.10
python experiments/rebuild.py fetch --row 3605
python experiments/rebuild.py axes --row 3605
python experiments/rebuild.py prepare --row 3605
python experiments/forecast.py 3605 cache example-output
```

Check `example-output/scores.json`. The reference validation run used 1,997 iterations and gave an absolute error sum of 65.89355 ppm for 600 forecasts in `low`. To score the 2025 test groups with the same inputs, run `python experiments/forecast.py 3606 cache test-output`.

## Compare inputs on the same cases

Using the hourly grid from the example above, build the 1,214 eligible cases and score persistence with three local readings.

```sh
python experiments/rebuild.py pairs --collection AQS --pollutant CO
python experiments/control_run.py cache/AQS_CO_pairs.npz persistence.npz --arm F0
```

The expected mean absolute error is 0.08658 ppm. The collection names are `AQS` for EPA and `STANDARD` or `MULTIYEAR_STABLE` for the two EEA station sets. Choose a new output filename for each comparison. The [masks](experiments/masks.csv) give the hours for each input.

For other experiments, use the same row for all four forecast commands. Rows with the same network, pollutant, horizon, seed and input share a prepared cache. For complete grids, use `--network EPA` or `--network EEA` in place of `--row` for `fetch` and `axes`. Install PyArrow for EEA records. Set `--axes` to a fresh grid directory and pass that path to `prepare` or `pairs`. Repeating `fetch` reuses files of the recorded size. Providers may revise historical records.

See the [model versions](experiments/weights.json), [upstream implementations](experiments/vendors.json) and `python experiments/control_run.py --help` for the pretrained models.

## License

Original project code is licensed under the MIT License.
