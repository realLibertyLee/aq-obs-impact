"""Compare adding a neighbor with restoring the same six local hours.

A, B and C denote one day, a masked week and a week with local history.
For F the local reading at the origin remains visible. For O the original
latest reading is six hours old, so restoring the six local hours also changes recency.
The dF and dO columns equal the MAE after restoration minus the MAE with
the neighbor. The physical scale uses concentration units. The std scale
divides each error by the target series training standard deviation.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from resampling import components, day_counts

h = Path.cwd()
data = pd.DataFrame(
    dict(np.load(Path(__file__).resolve().parents[1] / "inputs/cells.npz", allow_pickle=False))
)

dates = day_counts(include_original=True)


loss_columns = [k for k in data if k.startswith(("std_", "physical_"))]
normalized_columns = [k for k in loss_columns if k.startswith("std_")]


def paired_means(cells, columns, group_ids, group_draws):
    """Row zero is the point estimate. Other rows use matched date and station draws."""
    sums = cells[columns + ["mass"]].to_numpy()
    days = cells.day.to_numpy()
    batches = []
    # Limit the size of the draw-by-cell matrix.
    for start in range(0, len(dates), 100):
        batch = slice(start, start + 100)
        weights = dates[batch, days] * group_draws[batch, group_ids]
        batches.append(weights @ sums)
    totals = np.vstack(batches)
    with np.errstate(invalid="ignore"):
        means = totals[:, :-1] / totals[:, [-1]]
    return pd.DataFrame(means, columns=columns)


records = []


def add_results(variant, pollutant, raw, scale, unit, n):
    """Compute gains over the original input and the advantage over restoration."""
    t = raw.filter(regex="^" + scale + "_").copy()
    t.columns = [str(k)[len(scale) + 1 :] for k in t.columns]
    out = {}
    for pre in dict.fromkeys(k[:-3] for k in t):
        cfg, model = pre.split("_")
        for age in ["F", "O"]:
            # The masked week has no OT input for the older local reading.
            if cfg == "B" and age == "O":
                continue
            base, near, rest = [t[pre + "_" + age + k].to_numpy() for k in ["0", "S", "T"]]
            for metric, u in zip(
                [age + "0", age + "S", age + "T", "g" + age, "r" + age, "d" + age],
                [base, near, rest, base - near, base - rest, rest - near],
            ):
                out[(model, cfg, metric)] = u
    names = list(out)
    arr = np.stack(list(out.values()), axis=1)
    ok = np.isfinite(arr[:, 0])
    assert ok[0] and np.isfinite(arr[ok]).all() and np.isnan(arr[~ok]).all()
    q = np.quantile(arr[ok][1:], [0.025, 0.975], axis=0)
    for j, (model, cfg, metric) in enumerate(names):
        records.append(
            (
                variant,
                pollutant,
                model,
                cfg,
                scale,
                unit,
                n,
                metric,
                arr[0, j],
                q[0, j],
                q[1, j],
                int(ok.sum() - 1),
            )
        )


for variant, collection in data.groupby("variant"):
    # Within a pollutant the graph uses only its stations. The pooled graph
    # assigns one draw to a shared station across all six pollutants.
    pooled_draws = components(collection.pooled.max() + 1, 814152, include_original=True)
    pooled = []
    for pollutant, cells in collection.groupby("pollutant"):
        local_draws = components(cells.local.max() + 1, 53062026, include_original=True)
        means = paired_means(cells, loss_columns, cells.local.to_numpy(), local_draws)
        for scale in ["std", "physical"]:
            unit = cells.unit.iloc[0] if scale == "physical" else "SD"
            add_results(variant, pollutant, means, scale, unit, int(cells.mass.sum()))
        pooled.append(
            paired_means(cells, normalized_columns, cells.pooled.to_numpy(), pooled_draws)
        )
    assert len(pooled) == 6
    add_results(variant, "EQUAL6", sum(pooled) / 6, "std", "SD", int(collection.mass.sum()))

r = pd.DataFrame(
    records,
    columns="variant pollutant model config scale unit nq metric estimate lo hi valid".split(),
)
index = "variant pollutant model config scale unit nq valid".split()
d = r.pivot(index=index, columns="metric", values=["estimate", "lo", "hi"])
d.columns = [(a + "_" if a != "estimate" else "") + b for a, b in d.columns]
d = d.reset_index()
for k, baseline in [("gF", "F0"), ("rF", "F0"), ("gO", "O0"), ("rO", "O0")]:
    d["pct_" + k] = 100 * d[k] / d[baseline]
d.to_csv(h / "cases.csv", index=False)
