"""Compare transitions with hours that remain in the same solar phase."""

from itertools import product

import numpy as np
import pandas as pd

from design import calculate, d, datew, groupw, h, summarize

rec = []
sup = []
loo = []
pcs = []
tasks = {
    "primary": {},
    "sunrise": dict(direction="rise"),
    "sunset": dict(direction="set"),
    "month": dict(strata=("site", "month")),
    "pair": dict(strata=("site", "source", "season")),
    "equal": dict(equal=True),
    "start": dict(phase="start"),
    "end": dict(phase="end"),
    "unadjusted": dict(strata=()),
    "other_engine": dict(phase="second"),
}


def collect(v, p, key, X):
    for (hours, m, k), vals in X.items():
        rec.append([v, p, key, hours, m, k, *summarize(vals)])


for v, part in d.groupby("variant"):
    pooled = groupw(part.pooled.max() + 1, 814152)
    joint = {}
    for p, z in part.groupby("pollutant"):
        gg = groupw(z.local.max() + 1, 53062026)
        joint[p], _ = calculate(z, pooled, graph="pooled")
        for key, args in tasks.items():
            if p != "O3" and key not in ["primary", "sunrise", "sunset"]:
                continue
            vals, support = calculate(z, gg, **args)
            collect(v, p, key, vals)
            sup.append([v, p, key, *support])
            if p == "O3" and key == "primary":
                st = sorted(z.site.unique())
                params = groupw(z.local.max() + 1, 53062026)[:1]
                # Point estimates for jackknife omission of whole target stations
                for sid in st:
                    sub = z[z.site != sid]
                    res, _ = calculate(sub, params, base_date=datew[:1])
                    for hours, m in product([24, 168], ["chronos", "gamma"]):
                        loo.append([v, hours, m, st.index(sid), res[hours, m, "difference"][0]])
        for ph, g in z.groupby("phase"):
            for hours, m in product([24, 168], ["chronos", "gamma"]):
                x, y = [np.average(g[f"{m}_{hours}_{t}"], weights=g.mass) for t in "FO"]
                pcs.append([v, p, hours, m, ph, g.qid.nunique(), g.site.nunique(), x, y, y - x])
    delta = {
        k: joint["O3"][k] - np.mean([j[k] for p, j in joint.items() if p != "O3"], axis=0)
        for k in joint["O3"]
    }
    collect(v, "O3_minus_others", "primary", delta)
pd.DataFrame(
    rec,
    columns="variant pollutant comparison hours model quantity estimate lo hi valid".split(),
).to_csv(h / "estimates.csv", index=False)
pd.DataFrame(
    sup,
    columns="variant pollutant comparison total eligible supported targets components retained_strata all_strata crossed overlap_mass".split(),
).to_csv(h / "support.csv", index=False)
pd.DataFrame(loo, columns="variant hours model omitted_number estimate".split()).to_csv(
    h / "omit.csv", index=False
)
pd.DataFrame(
    pcs, columns="variant pollutant hours model code cases targets gF gO I".split()
).to_csv(h / "raw.csv", index=False)
