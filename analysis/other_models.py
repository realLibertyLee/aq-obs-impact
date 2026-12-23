"""Compute the timing results for the fitted models and for blocks of consecutive observations."""

from pathlib import Path

import numpy as np
import pandas as pd
from resampling import day_counts

root = Path(__file__).resolve().parents[1]

W = day_counts(include_original=True)


def averaged(data, columns):
    result = {}
    for v, z in data.groupby("variant"):
        values = []
        for _, t in z.groupby("pollutant"):
            daily = t.groupby("day")[columns + ["mass"]].sum().reindex(range(365), fill_value=0)
            raw = W @ daily.to_numpy()
            values.append(raw[:, :-1] / raw[:, [-1]])
        assert len(values) == 6
        for c, a in zip(columns, np.mean(values, axis=0).T):
            result[v, c] = a
    return result


def confirm(y, r):
    q = y[1:][np.isfinite(y[1:])]
    np.testing.assert_allclose(
        [y[0], *np.quantile(q, [0.025, 0.975]), len(q)],
        [r.estimate, r.lo, r.hi, r.valid],
        rtol=1e-10,
        atol=1e-10,
    )


d = pd.DataFrame(dict(np.load(root / "inputs/blocks.npz", allow_pickle=False)))
blocks = averaged(d, [c for c in d if "_g_" in c])
for r in pd.read_csv(root / "results/timing/consecutive.csv").itertuples():

    def value(k, r=r):
        return blocks[r.variant, r.model + "_" + k]

    if r.metric in ("H3_age", "D1_age"):
        n = "3" if r.metric == "H3_age" else "12"
        y = value("g_stale" + n) - value("g_fresh" + n)
    else:
        y = value(r.metric)
    confirm(y, r)
d = pd.DataFrame(dict(np.load(root / "inputs/cells.npz", allow_pickle=False)))
results = averaged(
    d,
    [
        c
        for c in d
        if c.startswith(("std_A_", "std_C_")) and c.endswith(("F0", "FS", "O0", "OS"))
    ],
)
for r in pd.read_csv(root / "results/timing/fitted_models.csv").itertuples():
    cfg = {24: "A", 168: "C"}[r.w]
    f = {k: results[r.variant, f"std_{cfg}_{r.model}_{k}"] for k in ["F0", "FS", "O0", "OS"]}
    f.update(gF=f["F0"] - f["FS"], gO=f["O0"] - f["OS"])
    f["I"] = f["gO"] - f["gF"]
    confirm(f[r.metric], r)
