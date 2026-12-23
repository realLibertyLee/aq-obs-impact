"""Compare each pollutant with the other five using common bootstrap draws."""

from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from resampling import components as runs
from resampling import day_counts

d = Path.cwd()
df = pd.DataFrame(
    dict(np.load(Path(__file__).resolve().parents[1] / "inputs/cells.npz", allow_pickle=False))
)
a = pd.read_csv(d / "cases.csv", float_precision="round_trip")
a = a.set_index(["variant", "pollutant", "model", "config", "scale"])

tw = day_counts()


def resample(z, feat, net, weights):
    y = np.array(feat + [z.mass.values]).T
    n = z["day"].to_numpy()
    h = z[net].to_numpy()
    parts = [y.sum(0, keepdims=True)]
    for i in range(0, 2000, 80):
        parts.append((tw[i : i + 80, n] * weights[i : i + 80, h]) @ y)
    x = np.vstack(parts)
    with np.errstate(invalid="ignore", divide="ignore"):
        return x[:, :-1] / x[:, [-1]]


def summ(x):
    q = x[1:]
    q = q[np.isfinite(q)]
    return [x[0], *np.quantile(q, [0.025, 0.975]), len(q)]


def values(z, c, m, prefix="std"):
    def get(k):
        return z[prefix + "_" + c + "_" + m + "_" + k].to_numpy()

    b, n, local = get("F0"), get("FS"), get("FT")
    gr = {"neighbor": b - n, "restore": b - local, "advantage": local - n, "base": b}
    if c != "B" and prefix == "std":
        old = get("O0") - get("OS")
        gr.update(timing=old - (b - n), neighbor_older=old)
    return gr


results = []
diffs = []
windows = []
validation = []
for v, panel in df.groupby("variant"):
    n = panel.pooled.max() + 1
    weights = runs(n, 814152)
    parts = {}
    for p, z in panel.groupby("pollutant"):
        raw = {
            (c, m, k): f
            for c, m in product("ACB", ["gamma", "chronos"])
            for k, f in values(z, c, m).items()
        }
        sims = resample(z, list(raw.values()), "pooled", weights)
        parts[p] = dict(zip(raw, sims.T))
        for (c, m, k), vec in parts[p].items():
            if k in ["neighbor", "restore", "advantage"]:
                label = {"neighbor": "gF", "restore": "rF", "advantage": "dF"}[k]
                validation.append(abs(vec[0] - a.loc[v, p, m, c, "std"][label]))
        if p == "O3":
            keys = {
                (c, m, k): t
                for c, m in product("ABC", ["gamma", "chronos"])
                for k, t in values(z, c, m, "physical").items()
                if k in ["neighbor", "restore", "advantage"]
            }
            r0 = resample(z, list(keys.values()), "local", runs(z.local.max() + 1, 53062026))
            r = dict(zip(keys, r0.T))
            for m, k in product(["gamma", "chronos"], ["neighbor", "restore", "advantage"]):
                for cfg in ["A", "B", "C", "B-A", "C-A", "C-B"]:
                    vals = r[cfg[0], m, k]
                    if len(cfg) > 1:
                        vals = vals - r[cfg[-1], m, k]
                    ss = summ(vals)
                    if len(cfg) == 1:
                        label = {"neighbor": "gF", "restore": "rF", "advantage": "dF"}[k]
                        g = a.loc[v, p, m, cfg, "physical"]
                        validation.extend(
                            abs(
                                np.array(ss[:3])
                                - g[[label, "lo_" + label, "hi_" + label]].values
                            )
                        )
                    windows.append([v, z.unit.iloc[0], m, k, cfg, *ss])
    assert len(parts) == 6
    rows = {}
    for c, m, k in raw:
        pvals = {p: y[c, m, k] for p, y in parts.items()}
        stack = np.vstack(list(pvals.values()))
        ok = np.isfinite(stack).all(axis=0)
        all6 = stack[:, ok].mean(axis=0)
        if k in ["neighbor", "restore", "advantage"]:
            label = {"neighbor": "gF", "restore": "rF", "advantage": "dF"}[k]
            g = a.loc[v, "EQUAL6", m, c, "std"]
            validation.extend(
                abs(np.array(summ(all6)[:3]) - g[[label, "lo_" + label, "hi_" + label]].values)
            )
        for p in pvals:
            one = pvals[p][ok]
            rest = (all6 * 6 - one) / 5
            rows[c, m, k, p] = [one, rest, one - rest]
            results.append([v, p, c, m, k, *summ(one)[:3], *summ(rest)[:3], *summ(one - rest)])
    for (c, m, k, p), (u, r, t) in rows.items():
        if k == "advantage":
            assert np.allclose(t, rows[c, m, "neighbor", p][2] - rows[c, m, "restore", p][2])
        if m == "gamma":
            other = rows[c, "chronos", k, p][2]
            diffs.append([v, p, c, k, "gamma-chronos", *summ(t - other)])
        if c in ["B", "C"]:
            prev = rows["A", m, k, p][2]
            diffs.append([v, p, c, k, m + "_" + c + "-A", *summ(t - prev)])
assert max(validation) < 1e-10
res = pd.DataFrame(
    results,
    columns="collection pollutant window model quantity single single_low single_high other other_low other_high delta lo hi valid".split(),
)
res.to_csv(d / "pollutant_contrasts.csv", index=False)
pd.DataFrame(
    diffs, columns="collection pollutant window quantity contrast estimate lo hi valid".split()
).to_csv(d / "contrast_changes.csv", index=False)
pd.DataFrame(
    windows, columns="collection unit model quantity window estimate lo hi valid".split()
).to_csv(d / "ozone_windows.csv", index=False)

# Check how much any single comparator, including CO, affects the highlighted contrasts.
# These are point estimates only. Use a common omission on both sides of each model comparison.
loo = []
for (v, c, k), z in res.query(
    'window in ["A","C"] and quantity in ["timing","advantage"]'
).groupby(["collection", "window", "quantity"]):
    mat = z.pivot(index="pollutant", columns="model", values="single")
    for omit in sorted(set(mat.index) - {"O3"}):
        tmp = mat.loc["O3"] - mat.drop(["O3", omit]).mean()
        loo.append([v, c, k, omit, tmp.gamma, tmp.chronos, tmp.gamma - tmp.chronos])
loo = pd.DataFrame(
    loo, columns="collection window quantity omitted gamma chronos gamma_minus_chronos".split()
)
loo.to_csv(d / "ozone_leave_one_out.csv", index=False)
