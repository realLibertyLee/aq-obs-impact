"""Summarize local coverage, compare EPA gains and evaluate EEA predictor selection."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

INPUTS = Path(__file__).resolve().parents[1] / "inputs"
DRAWS = 2000


def local_history():
    """Count forecast occurrences across settings, including repeated draws of one target."""
    data = pd.read_csv(INPUTS / "history_counts.csv")
    assert not data.duplicated(["variant", "pollutant", "horizon_h", "seed"]).any()
    bins = [f"H{h}" for h in range(25)]
    assert data[bins].sum(axis=1).eq(600).all()
    assert data.current_valid.between(data.H24, 600 - data.H0).all()
    records = []
    for collection, frame in data.groupby("variant"):
        assert len(frame) == 90
        h = frame[bins].sum().to_numpy()
        row = dict(collection=collection, total=h.sum(), incomplete=h[:24].sum(),
                   complete=h[24], missing_one_or_two=h[22:24].sum(),
                   incomplete_with_current=frame.current_valid.sum() - h[24],
                   zero=h[0], near_zero=h[1:5].sum(), low=h[5:12].sum(),
                   medium=h[12:18].sum(), high=h[18:].sum())
        for label in ["incomplete", "zero", "near_zero", "low", "medium", "high"]:
            row[label + "_pct"] = 100 * row[label] / row["total"]
        records.append(row)
    pd.DataFrame(records).to_csv("local_history.csv", index=False)


def gain_draws(cells, stations, draws, models):
    """Apply a common station draw to the original, equally weighted settings."""
    n = cells.n.to_numpy()
    totals = cells.groupby("setting").n.transform("sum").to_numpy()
    weights = n / totals
    gains = cells[models].to_numpy()
    by_site = np.zeros((len(stations), len(models) + 1))
    values = np.column_stack([weights, gains * weights[:, None]])
    np.add.at(by_site, np.searchsorted(stations, cells.site), values)
    sample = np.vstack([by_site.sum(axis=0), draws @ by_site])
    assert (sample[:, 0] > 0).all()
    return sample[:, 1:] / sample[:, :1]


def support_differences(cells, labels, models):
    """Compare the separate zero group to each of the four nonzero support groups."""
    zero = cells[cells.g == 1]
    results = []
    for group in range(2, 6):
        other = cells[cells.g == group]
        stations = np.union1d(zero.site, other.site)
        n = len(stations)
        rng = np.random.default_rng([20261108, 0])
        draws = rng.multinomial(n, np.full(n, 1 / n), size=DRAWS)
        left = gain_draws(zero, stations, draws, models)
        right = gain_draws(other, stations, draws, models)
        difference = left - right
        low, high = np.quantile(difference[1:], [0.025, 0.975], axis=0)
        for i, model in enumerate(models):
            results.append(dict(model=model, other_group=labels[group], gain_zero=left[0, i],
                                gain_other=right[0, i], zero_minus_other=difference[0, i],
                                low=low[i], high=high[i], sites=n, draws=DRAWS))
    pd.DataFrame(results).to_csv("EPA_support_differences.csv", index=False)


def shared_stations(cells, models):
    """Use the same stations and the same relative station weights in both samples."""
    both = cells[cells.g == 1].merge(
        cells[cells.g == 0], on=["setting", "site"], suffixes=("_zero", "_natural"),
        validate="one_to_one"
    )
    assert both.setting.nunique() == 90
    sites, ids = np.unique(both.site, return_inverse=True)
    n = len(sites)
    rng = np.random.default_rng(20261224)
    weights = rng.multinomial(n, np.full(n, 1 / n), size=DRAWS)
    # The first row gives the observed estimates. The other rows resample whole sites.
    weights = np.vstack([np.ones(n), weights])
    estimates = np.zeros((DRAWS + 1, 2 * len(models)))
    columns = [name + suffix for suffix in ("_zero", "_natural") for name in models]
    for _, block in both.groupby("setting"):
        a, b = block.n_zero.to_numpy(), block.n_natural.to_numpy()
        overlap = a.astype(float) * b / (a + b)
        w = weights[:, ids[block.index]] * overlap
        assert (w.sum(axis=1) > 0).all()
        estimates += (w @ block[columns].to_numpy()) / w.sum(axis=1, keepdims=True)
    zero, natural = np.split(estimates / 90, 2, axis=1)
    diff = zero - natural
    low, high = np.quantile(diff[1:], [0.025, 0.975], axis=0)
    records = []
    for j, model in enumerate(models):
        records.append(dict(model=model, sites=n, settings=90, site_settings=len(both),
                            zero_n=both.n_zero.sum(), natural_n=both.n_natural.sum(),
                            gain_zero=zero[0, j], gain_natural=natural[0, j],
                            zero_minus_natural=diff[0, j], low=low[j], high=high[j], draws=DRAWS))
    pd.DataFrame(records).to_csv("EPA_shared_stations.csv", index=False)


def epa():
    spec = json.loads((INPUTS / "america.json").read_text())
    models = spec["models"]
    assert spec["groups"] == ["all_strata", "zero", "near_no_history", "low", "medium", "high"]
    with np.load(INPUTS / "america.npz", allow_pickle=False) as data:
        cells = pd.DataFrame(data["layout"], columns=["g", "setting", "site", "n"])
        errors = data["abs_sum"]
        cells[models] = ((errors[:, ::2] - errors[:, 1::2]) /
                         (data["scale"] * cells.n.to_numpy())[:, None])
    support_differences(cells, spec["groups"], models)
    shared_stations(cells, models)


def eea():
    """Fix each input on balanced validation error before selecting one predictor per sample."""
    d = pd.read_csv(INPUTS / "europe_cells.csv.gz", float_precision="round_trip")
    d["loss"] = d.absolute_error_sum / (d.n * d.scale)
    keys = ["site_set", "pollutant", "horizon", "seed", "model"]
    selection = (d.year == 2024) & d.group.isin(["low", "medium", "high"])
    losses = d[selection].groupby(keys + ["view"]).loss.mean().unstack()
    assert losses.shape == (900, 2) and losses.notna().all().all()
    choices = losses.idxmin(axis=1).rename("view").reset_index()
    scores = d[d.group.isin(["all_strata", "zero"])].merge(
        choices, on=keys + ["view"], validate="many_to_one"
    )
    groups = scores.groupby(["site_set", "year", "group", "model"])
    assert groups.size().eq(90).all()
    means = groups.loss.mean().unstack()
    records = []
    for collection, sample in means.groupby(level="site_set"):
        values = sample.loc[collection]
        natural = values.loc[(2024, "all_strata")].idxmin()
        for group in ("all_strata", "zero"):
            best = values.loc[(2024, group)].idxmin()
            baseline = values.loc[(2025, group), natural]
            for model in means.columns:
                test = values.loc[(2025, group), model]
                records.append(dict(collection=collection, sample=group, model=model,
                                    validation_mae=values.loc[(2024, group), model],
                                    validation_winner=best, test_mae=test,
                                    natural_validation_winner=natural,
                                    pct_reduction_vs_natural_choice=100 * (1 - test / baseline)))
    pd.DataFrame(records).to_csv("EEA_validation.csv", index=False)


if __name__ == "__main__":
    local_history()
    epa()
    eea()
