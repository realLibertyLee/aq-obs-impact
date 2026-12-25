"""Count observed three-reading schedules and estimate timing intervals for fitted models."""

from pathlib import Path

import numpy as np
import pandas as pd

from resampling import components, day_counts

INPUTS = Path(__file__).resolve().parents[1] / "inputs"


def patterns():
    d = pd.read_csv(INPUTS / "coverage.csv")
    assert d.groupby("qid").age_pattern.nunique().eq(1).all()
    cases = d.drop_duplicates("qid")
    ages = np.sort(np.array([list(map(int, v.split())) for v in cases.age_pattern]), axis=1)
    assert ages.shape == (5262, 3)
    consecutive = (np.diff(ages, axis=1) == 1).all(axis=1)
    row = dict(occurrences=len(d), cases=len(cases), consecutive=consecutive.sum(),
               pct_consecutive=100 * consecutive.mean(),
               ages_0_12_23=(ages == [0, 12, 23]).all(axis=1).sum(),
               ages_6_12_23=(ages == [6, 12, 23]).all(axis=1).sum())
    pd.DataFrame([row]).to_csv("three_readings.csv", index=False)


def joint_timing():
    """Apply the same day and component draws to both schedules and both predictors."""
    dates = day_counts(include_original=True)
    with np.load(INPUTS / "cells.npz", allow_pickle=False) as data:
        frame = pd.DataFrame(dict(data))
    models = ["Ridge", "CatBoost"]
    results = []
    for variant, collection in frame.groupby("variant"):
        station_draws = components(collection.pooled.max() + 1, include_original=True)
        means = []
        for _, cells in collection.groupby("pollutant"):
            metrics = []
            for model in models:
                prefix = "std_A_" + model + "_"
                fresh = cells[prefix + "F0"] - cells[prefix + "FS"]
                older = cells[prefix + "O0"] - cells[prefix + "OS"]
                metrics.append(older - fresh)
            values = np.column_stack([cells.mass] + metrics)
            totals = []
            for start in range(0, len(dates), 100):
                batch = slice(start, start + 100)
                w = dates[batch, cells.day.to_numpy()] * station_draws[batch, cells.pooled.to_numpy()]
                totals.append(w @ values)
            totals = np.vstack(totals)
            with np.errstate(invalid="ignore"):
                means.append(totals[:, 1:] / totals[:, :1])
        assert len(means) == 6
        # A replicate is usable only if all six pollutant means are defined.
        for model, samples in zip(models, np.mean(means, axis=0).T):
            draws = samples[1:][np.isfinite(samples[1:])]
            low, high = np.quantile(draws, [0.025, 0.975])
            results.append(dict(variant=variant, model=model, hours=24, estimate=samples[0],
                                low=low, high=high, valid=len(draws)))
    pd.DataFrame(results).to_csv("fitted_joint.csv", index=False)


if __name__ == "__main__":
    patterns()
    joint_timing()
