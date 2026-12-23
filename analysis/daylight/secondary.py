"""Follow-up analysis motivated by inspection of the four unadjusted means."""

from itertools import product

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix

from design import calculate, d, datew, groupw, h, summarize


def four(z, graph, groups):
    # Equal phase composition within the same station-season stratum
    g = pd.factorize(pd.MultiIndex.from_frame(z[["site", "season"]]))[0]
    B = csr_matrix((np.ones(len(g)), (g, np.arange(len(g)))), shape=(max(g) + 1, len(g)))
    M = z.mass.to_numpy()
    phase = z.phase.to_numpy()
    assert max(phase) < 4
    all4 = np.ones(max(g) + 1, dtype=bool)
    for i in range(4):
        all4 &= B @ (M * (phase == i)) > 0
    n = z.loc[all4[g]].qid.nunique()
    out = []
    X = np.stack(
        [
            (z[f"{m}_{hours}_O"] - z[f"{m}_{hours}_F"]).values
            for hours, m in product([24, 168], ["chronos", "gamma"])
        ],
        axis=1,
    )
    for j in range(0, 2001, 100):
        w = (datew[j : j + 100, z.day.values] * groups[j : j + 100, z[graph].values]) * M[
            None, :
        ]
        a = np.stack([(B @ (w * (phase == i)).T).T for i in range(4)], axis=-1)
        with np.errstate(divide="ignore", invalid="ignore"):
            ov = 1 / np.sum(1 / a, axis=-1)
            mx = np.where(a > 0, ov[:, :, None] / a, 0)
            vals = [
                (w * (phase == i) * mx[:, g, i]) @ X / ov.sum(axis=1, keepdims=True)
                for i in range(4)
            ]
        out.append(np.stack(vals, axis=-1))
    Y = np.vstack(out)
    results = {}
    for i, (hours, m) in enumerate(product([24, 168], ["chronos", "gamma"])):
        night, rise, sunset, day = Y[:, i].T
        for key, v in [
            ("all4_dawn_dusk", rise - sunset),
            ("all4_day_night", day - night),
            ("direction_interaction", (rise - sunset) - (day - night)),
            ("crossing_all4", ((rise - day) + (sunset - night)) / 2),
        ]:
            results[hours, m, key] = v
    return results, (n, all4.sum())


rec = []
sid = []
omit = []


def save(v, p, test, r):
    for (hours, m, k), x in r.items():
        rec.append([v, p, test, hours, m, k, *summarize(x)])


for v, group in d.groupby("variant"):
    pool = groupw(group.pooled.max() + 1, 814152)
    res = {}
    for pol, z in group.groupby("pollutant"):
        GG = groupw(z.local.max() + 1, 53062026)
        tests = ["rise_set", "day_night", "tday", "old_day"]
        res[pol] = {}
        for key in tests:
            vals, sup = calculate(z, GG, direction=key)
            save(v, pol, key, vals)
            sid.append([v, pol, key, *sup])
            vals, _ = calculate(z, pool, "pooled", direction=key)
            res[pol][key] = vals
            if pol != "O3" or key not in ["rise_set", "tday"]:
                continue
            for suff, opts in [
                ("start", dict(phase="start")),
                ("end", dict(phase="end")),
                ("equal", dict(equal=True)),
                ("pair", dict(strata=("site", "source", "season"))),
                ("month", dict(strata=("site", "month"))),
            ]:
                r, u = calculate(z, GG, direction=key, **opts)
                save(v, pol, key + "_" + suff, r)
                sid.append([v, pol, key + "_" + suff, *u])
            st = sorted(z.site.unique())
            for j, i in enumerate(st):
                x, _ = calculate(z[z.site != i], GG[:1], base_date=datew[:1], direction=key)
                omit.append([v, key, j, x[24, "chronos", "difference"][0]])
        if pol == "O3":
            vals, (n, k) = four(z, "local", GG)
            save(v, pol, "four_cells", vals)
            sid.append(
                [
                    v,
                    pol,
                    "four_cells",
                    z.qid.nunique(),
                    z.qid.nunique(),
                    n,
                    None,
                    None,
                    k,
                    None,
                    None,
                    None,
                ]
            )
    for t in tests:
        adj = {
            k: res["O3"][t][k] - np.mean([m[t][k] for p, m in res.items() if p != "O3"], axis=0)
            for k in res["O3"][t]
        }
        save(v, "O3_minus_others", t, adj)
r = pd.DataFrame(
    rec,
    columns="variant pollutant comparison hours model quantity estimate lo hi valid".split(),
)
r.to_csv(h / "secondary_estimates.csv", index=False)
pd.DataFrame(
    sid,
    columns="variant pollutant comparison total eligible supported targets components retained_strata all_strata first overlap_mass".split(),
).to_csv(h / "secondary_support.csv", index=False)
pd.DataFrame(omit, columns="variant comparison omitted_number estimate".split()).to_csv(
    h / "secondary_omit.csv", index=False
)
