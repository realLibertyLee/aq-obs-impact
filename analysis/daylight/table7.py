"""Cross-check the daylight contrasts by weighted regression and construct Table 7."""

from itertools import product

import numpy as np
import pandas as pd

from design import d, h

s4 = h
T = pd.read_csv(s4 / "pollutant_contrasts.csv", float_precision="round_trip").query(
    'quantity=="timing"'
)
err = []
n = 0
for m in ["chronos", "gamma"]:
    for w, win in [(24, "A"), (168, "C")]:
        d["signed"] = d[f"{m}_{w}_O"] - d[f"{m}_{w}_F"]
        for (v, p), t in d.groupby(["variant", "pollutant"]):
            expected = T[
                (T["window"] == win) & (T.collection == v) & (T.pollutant == p) & (T.model == m)
            ].single.item()
            err.append(abs(np.average(t.signed, weights=t.mass) - expected))
            n += 1
assert n == 72 and max(err) < 1e-12
rep = pd.concat(
    [
        pd.read_csv(h / f, float_precision="round_trip")
        for f in ["estimates.csv", "secondary_estimates.csv"]
    ]
)
rep = rep[(rep.hours == "24") & (rep.model == "chronos")]
rng = np.random.default_rng(53062026)
dates = np.vstack(
    [
        np.ones(365, dtype=int),
        *[
            np.bincount(
                (rng.integers(0, 365, 14).repeat(28)[:365] + np.arange(365) % 28) % 365,
                minlength=365,
            )
            for _ in range(2000)
        ],
    ]
)


def sets(t):
    phase = t.phase.to_numpy()
    return [
        np.isin(phase, [1, 2]),
        phase % 2 == 1,
        np.where(np.isin(phase, [1, 2]), phase == 1, -1),
    ]


def run(t, graph, cond):
    good = cond >= 0
    group = pd.factorize(t.site * 4 + t.season)[0]
    which = (group * 2 + np.clip(cond, 0, 1)).astype(int)
    k = group.max() * 2 + 2
    count = t.mass.to_numpy() * good
    response = t.chronos_24_O.to_numpy() - t.chronos_24_F.to_numpy()
    gid = t[graph].to_numpy()
    seed = 53062026 if graph == "local" else 814152
    num = (
        d[d.variant == t.variant.iloc[0]][graph].max() if graph == "pooled" else gid.max()
    ) + 1
    sample = np.vstack(
        [
            np.ones(num),
            np.random.default_rng(seed).multinomial(num, np.full(num, 1 / num), 2000),
        ]
    )
    day = t.day.to_numpy()
    result = []
    for r in range(2001):
        # Frisch-Waugh-Lovell on the two response levels in each stratum
        w = count * dates[r, day] * sample[r, gid]
        A, B = np.bincount(which, w, minlength=k).reshape(-1, 2).T
        a, b = np.bincount(which, response * w, minlength=k).reshape(-1, 2).T
        j = (A * B) > 0
        den = (A + B)[j]
        result.append(
            np.sum((A[j] * b[j] - B[j] * a[j]) / den) / np.sum(A[j] * B[j] / den)
            if len(den)
            else np.nan
        )
    return np.array(result)


errors = []


def confirm(r, v, p, key):
    row = rep[
        (rep.variant == v)
        & (rep.pollutant == p)
        & (rep.comparison == key)
        & (rep.quantity == "difference")
    ].iloc[0]
    assert np.isfinite(r[1:]).sum() == row.valid
    errors.extend(
        abs(
            np.array([r[0], *np.nanpercentile(r[1:], [2.5, 97.5])])
            - row[["estimate", "lo", "hi"]].astype(float).to_numpy()
        )
    )


for v, allv in d.groupby("variant"):
    for i, key in enumerate(["primary", "tday", "rise_set"]):
        pool = {}
        for p, t in allv.groupby("pollutant"):
            cond = sets(t)[i].astype(int)
            if p == "O3":
                confirm(run(t, "local", cond), v, p, key)
            pool[p] = run(t, "pooled", cond)
        ozone = pool.pop("O3")
        confirm(ozone - sum(pool.values()) / 5, v, "O3_minus_others", key)
assert max(errors) < 1e-12
# Build each row directly from the estimated contrasts and linked case counts.

rebuilt = []
for comparison, collection in product(
    ("primary", "rise_set", "tday"), ("AQS", "STANDARD", "MULTIYEAR_STABLE")
):
    t = d[(d.variant == collection) & (d.pollutant == "O3")].copy()
    col = sets(t)[["primary", "tday", "rise_set"].index(comparison)].astype(int)
    t["group"] = col
    g = (
        t[t.group >= 0]
        .groupby(["site", "season", "group"])
        .mass.sum()
        .unstack("group")
        .dropna()
    )
    z = rep[
        (rep.variant == collection) & (rep.comparison == comparison) & (rep.pollutant == "O3")
    ].set_index("quantity")
    y = [
        z.estimate["cross"],
        z.estimate["same"],
        z.estimate["difference"],
        z.lo["difference"],
        z.hi["difference"],
    ]
    rebuilt.append([comparison, collection, *g.sum().tolist()[::-1], *y])
d["older"] = d.A_chronos_O0 - d.A_chronos_OS
d["current"] = d.A_chronos_F0 - d.A_chronos_FS
phys = pd.read_csv(h / "physical.csv")
for v, t in d[d.pollutant == "O3"].groupby("variant"):
    data = t.copy()
    data["state"] = t.phase % 2
    factor = 1000 if v == "AQS" else 1
    for field, col in [("older", "gO_diff"), ("current", "gF_diff")]:
        # Weighted least squares within target station by season.
        w = data.mass

        def avg(x, w=w, data=data):
            return (w * x).groupby([data.site, data.season]).transform("sum") / w.groupby(
                [data.site, data.season]
            ).transform("sum")

        dummy = data.state - avg(data.state)
        effect = (
            factor * (dummy * w * (data[field] - avg(data[field]))).sum() / (w * dummy**2).sum()
        )
        raw = phys[
            (phys.variant == v)
            & (phys.hours == 24)
            & (phys.comparison == "tday")
            & (phys.model == "chronos")
            & (phys.quantity == col)
        ]
        assert abs(effect - raw.estimate.item()) < 1e-12
        if v == "AQS":
            assert round(effect, 2) == {"older": 0.49, "current": -0.04}[field]
columns = "comparison collection n_first n_second first second difference low high".split()
pd.DataFrame(rebuilt, columns=columns).to_csv(h / "table7.csv", index=False)
