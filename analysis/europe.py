"""Replay the two validation criteria and resample whole tasks with all five seeds."""

from pathlib import Path

import numpy as np
import pandas as pd

base = Path(__file__).resolve().parents[1] / "inputs"


def read(name):
    return pd.read_csv(base / name, float_precision="round_trip")


data = read("europe_cells.csv.gz")
seeds = (
    read("europe_seeds.csv")
    .set_index(["site_set", "criterion", "group", "model"])
    .bootstrap_seed
)
ids = np.load(base / "europe_ids.npz", allow_pickle=False)
keys = "site_set model pollutant horizon seed".split()
assert (data.scale > 0).all() and not data.duplicated(keys + ["group", "year", "view"]).any()
assert (
    data.groupby("year site_set pollutant horizon seed group".split())
    .alignment.nunique()
    .eq(1)
    .all()
)
data["risk"] = data.absolute_error_sum / (data.n * data.scale)
keep = []
for criterion, groups in [
    ("sparse_equal3", ["low", "medium", "high"]),
    ("all_strata", ["all_strata"]),
]:
    v = data[(data.year == 2024) & data.group.isin(groups)]
    assert len(v) == 1800 * len(groups)
    a = v.groupby(keys + ["view"]).risk.mean().unstack()
    assert a.shape == (900, 2) and a.notna().all().all()
    # Deterministic column order resolves equal validation losses.
    keep.append(a.idxmin(axis=1).rename("winner").reset_index().assign(criterion=criterion))
test = (
    pd.concat(keep)
    .rename(columns={"winner": "view"})
    .merge(data[data.year == 2025], on=keys + ["view"])
)
assert len(test) == 10800
pol = ["CO", "NO2", "SO2", "PM25", "PM10", "O3"]
grid = pd.MultiIndex.from_product([pol, [6, 12, 24], [10, 20, 30, 40, 50]])
rows = []
margins = {}
for (v, c, g), d in test.groupby(["site_set", "criterion", "group"]):
    x = d.pivot(index=["pollutant", "horizon", "seed"], columns="model", values="risk").reindex(
        grid
    )
    assert x.shape == (90, 5) and x.notna().all().all()
    site, query, point, setting = ids[v + "__" + g].T
    counts = d.pivot(
        index=["pollutant", "horizon", "seed"], columns="model", values="n"
    ).sort_index()
    assert (counts.to_numpy() == np.bincount(setting)[:, None]).all()
    for m in [*x, "CatBoost_to_TabPFN"]:
        values = (x[m] if m in x else x.CatBoost - x.TabPFN).to_numpy().reshape(18, 5)
        rng = np.random.default_rng(seeds.loc[v, c, g, m])
        boot = rng.multinomial(18, np.full(18, 1 / 18), size=2000) @ values.mean(1) / 18
        if m == "CatBoost_to_TabPFN" and g in ("zero", "all_strata"):
            margins[v, c, g] = (values.mean(axis=1), boot)
        rows.append(
            [
                v,
                c,
                g,
                m,
                values.mean(),
                *np.quantile(boot, [0.025, 0.975]),
                "training SD; lower risk or positive CatBoost minus TabPFN",
                len(site),
                len(np.unique(point)),
                len(np.unique(query)),
                len(np.unique(site)),
                len(np.unique(setting)),
                len(values),
            ]
        )
pd.DataFrame(
    rows,
    columns="site_set criterion group model point low high unit n unique_point_queries unique_station_queries sites settings tasks".split(),
).to_csv("EEA_rankings.csv", index=False)

# Compare the same 18 tasks under both sampling schemes. The two samples
# share task draws, so subtract their margins in each replicate.
changes = []
for v, c, g in margins:
    if g != "zero":
        continue
    assert seeds[v, c, g, "CatBoost_to_TabPFN"] == seeds[v, c, "all_strata", "CatBoost_to_TabPFN"]
    zero, zero_draws = margins[v, c, g]
    natural, natural_draws = margins[v, c, "all_strata"]
    change = zero - natural
    changes.append([
        v, c, natural.mean(), zero.mean(), change.mean(),
        *np.quantile(zero_draws - natural_draws, [0.025, 0.975]),
        int((change > 0).sum()), len(change),
    ])
pd.DataFrame(
    changes,
    columns="site_set criterion natural zero zero_minus_natural low high tasks_positive tasks".split(),
).to_csv("EEA_margin_changes.csv", index=False)
