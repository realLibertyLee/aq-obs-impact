"""Joint uncertainty for the six-pollutant mean and each of its six omissions."""

from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from resampling import components, day_counts

here = Path.cwd()
z = pd.DataFrame(
    dict(np.load(Path(__file__).resolve().parents[1] / "inputs/cells.npz", allow_pickle=False))
)
arg = pd.read_csv(here / "cases.csv", float_precision="round_trip")
arg = arg.query('pollutant=="EQUAL6"').set_index(["variant", "model", "config"])


dw = day_counts()
runs = list(product(("gamma", "chronos"), ("A", "C")))
deltas = []
output = []
for v, sub in z.groupby("variant"):
    n = sub.pooled.max() + 1
    g = components(n)
    vals = []
    labels = []
    for p, r in sub.groupby("pollutant"):
        labels.append(p)
        differences = np.column_stack(
            [r["std_" + c + "_" + m + "_FT"] - r["std_" + c + "_" + m + "_FS"] for m, c in runs]
            + [r.mass]
        )
        y = np.vstack(
            [
                differences.sum(axis=0),
                *[
                    (dw[i : i + 100, r.day] * g[i : i + 100, r.pooled]) @ differences
                    for i in range(0, 2000, 100)
                ],
            ]
        )
        with np.errstate(invalid="ignore"):
            vals.append(y[:, :-1] / y[:, [-1]])
    vals = np.array(vals)
    ok = np.isfinite(vals).all(axis=(0, 2))
    vals = vals[:, ok, :]
    full = vals.mean(axis=0)

    def bound(a):
        return [a[0], *np.quantile(a[1:], [0.025, 0.975])]

    for j, (m, c) in enumerate(runs):
        rec = arg.loc[v, m, c]
        assert len(full) - 1 == rec.valid
        deltas.extend(
            np.abs(bound(full[:, j]) - rec[["dF", "lo_dF", "hi_dF"]].to_numpy(dtype=float))
        )
        for i, p in enumerate(labels):
            rest = np.delete(vals[:, :, j], i, axis=0).mean(axis=0)

            output.append(
                [
                    v,
                    m,
                    c,
                    p,
                    len(full) - 1,
                    *bound(full[:, j]),
                    *bound(rest),
                    *bound(rest - full[:, j]),
                ]
            )
d = pd.DataFrame(
    output,
    columns="variant model config omitted valid all6 lo6 hi6 other5 lo5 hi5 change change_lo change_hi".split(),
)
assert len(d) == 72 and max(deltas) < 1e-12
d.to_csv(here / "omission_intervals.csv", index=False)
v = d.query("all6*other5<0")
assert len(v) == 1 and v.iloc[0].omitted == "O3"
