"""Recalculate timing, block intervals, contributions and the fixed exclusion from paired absolute errors."""

from pathlib import Path

import numpy as np
import pandas as pd
from resampling import components, day_counts

root = Path(__file__).resolve().parents[1]


def read(stem):
    return pd.read_csv(
        root / "results" / "timing" / (stem + ".csv"), float_precision="round_trip"
    )


cases = pd.DataFrame(dict(np.load(root / "inputs/timing.npz", allow_pickle=False)))

weights = {"d" + str(length): day_counts(length) for length in (7, 14, 28)}
for variant, group in cases.groupby("variant"):
    weights[variant + "__EQUAL6"] = components(group.component.max() + 1)

assert len(cases) == 29173 and cases.case.nunique() == 29171
assert (cases.groupby("case").mass.sum() == 1).all()
assert (cases.scale > 0).all()
features = {}
for config in "ABC":
    for model in ("gamma", "chronos"):
        arm = {
            k: cases[f"{config}_{model}_{k}"] / cases.scale for k in ("F0", "FS", "O0", "OS")
        }
        arm.update(
            gF=arm["F0"] - arm["FS"],
            gO=arm["O0"] - arm["OS"],
            age0=arm["O0"] - arm["F0"],
            ageS=arm["OS"] - arm["FS"],
        )
        arm["I"] = arm["gO"] - arm["gF"]
        for name, values in arm.items():
            features[config, model, name] = values
    features[config, "gap", "J"] = (
        features[config, "gamma", "I"] - features[config, "chronos", "I"]
    )
F = pd.DataFrame(features)  # Columns are (window, predictor, contrast).


def simulations(z, mode):
    # Collapse by date, or jointly by date and connected component.
    key = z.day.to_numpy()
    if mode == "joint":
        key = key + 365 * z.component.to_numpy()
    x = F.loc[z.index].multiply(z.mass, axis=0).to_numpy()
    distinct, ind = np.unique(key, return_inverse=True)
    scores = np.zeros((len(distinct), x.shape[1] + 1))
    np.add.at(scores, ind, np.column_stack([x, z.mass]))
    calendar = weights["d28" if mode == "joint" else "d" + mode]
    out = [scores.sum(axis=0, keepdims=True)]
    for i in range(0, len(calendar), 120):
        w = calendar[i : i + 120, distinct % 365].astype(float)
        if mode == "joint":
            w *= weights[z.variant.iloc[0] + "__EQUAL6"][i : i + 120, distinct // 365]
        out.append(w @ scores)
    r = np.vstack(out)
    with np.errstate(divide="ignore", invalid="ignore"):
        return r[:, :-1] / r[:, [-1]]


def series(M, config, model, metric):
    def get(c):
        return M[:, F.columns.get_loc((c, model, metric))]

    return get(config) if len(config) == 1 else get(config[0]) - get(config[2])


def stats(v):
    y = v[1:][np.isfinite(v[1:])]
    return [v[0], *(np.quantile(y, [0.025, 0.975]) if len(y) else [np.nan, np.nan]), len(y)]


def same(a, b):
    np.testing.assert_allclose(a, b, atol=1e-10, rtol=1e-10, equal_nan=True)


reference = read("timing")
influence = read("influence")
shares = read("net_shares")
parts = read("contributions")
length = read("longer_window_pct")
selected = set()
seen = 0
for variant, pop in cases.groupby("variant"):
    sims = {}
    for mode in ["7", "14", "28", "joint"]:
        p = {pol: simulations(t, mode) for pol, t in pop.groupby("pollutant")}
        sims[mode] = {**p, "EQUAL6": np.mean(list(p.values()), axis=0)}
    for r in reference[reference.variant == variant].itertuples():
        if r.weighting == "point":
            omit = r.scope[5:]
            M = np.mean(
                [c[:1] for key, c in sims["28"].items() if key not in (omit, "EQUAL6")], axis=0
            )
        else:
            M = sims[r.weighting][r.pollutant]
        same(stats(series(M, r.config, r.model, r.metric)), [r.estimate, r.lo, r.hi, r.valid])
        seen += 1
    for config in ["B-A", "C-A", "C-B"]:
        # Rank anew for signed shares. Keep the B-A selection for the separate exclusion check.
        u = pop[["pollutant", "case"]].copy()
        u["delta"] = (
            F.loc[pop.index, (config[0], "gap", "J")]
            - F.loc[pop.index, (config[2], "gap", "J")]
        ) * pop.mass
        q = u.groupby(["pollutant", "case"]).delta.sum().reset_index()
        q["part"] = q.delta / (6 * q.groupby("pollutant").case.transform("size"))
        q["rank"] = q.groupby("pollutant").part.transform(
            lambda s: s.abs().rank(ascending=False, method="first")
        )
        head = q[q["rank"] <= 3].sort_values(["pollutant", "rank"])
        assert len(head) == 18
        sx = parts[(parts.variant == variant) & (parts.config == config)].sort_values(
            ["pollutant", "absolute_rank"]
        )
        assert sx.pollutant.tolist() == head.pollutant.tolist()
        same(head.part, sx.signed_contribution)
        target = shares[(shares.variant == variant) & (shares.config == config)].iloc[0]
        same(
            [
                len(q),
                len(head),
                q.part.sum(),
                head.part.sum(),
                q.part.sum() - head.part.sum(),
                100 * head.part.sum() / q.part.sum(),
            ],
            [
                target.cases,
                target.selected,
                target.full_change,
                target.selected_contribution,
                target.remaining_contribution,
                target.net_share_pct,
            ],
        )
        if config == "B-A":
            selected.update(head.case)
            remaining = pop[~pop.case.isin(head.case)]
            reduced = np.mean(
                [simulations(z, "joint") for _, z in remaining.groupby("pollutant")], axis=0
            )
        check = influence[(influence.variant == variant) & (influence.config == config)].iloc[0]
        allcases = stats(series(sims["joint"]["EQUAL6"], config, "gap", "J"))
        outside = stats(series(reduced, config, "gap", "J"))
        same(allcases[:3], [check.J_change_full, check.lo_full, check.hi_full])
        same(
            outside,
            [check.J_change_outside, check.lo_outside, check.hi_outside, check.valid_outside],
        )
    for r in length[length.collection == ("EPA" if variant == "AQS" else variant)].itertuples():
        model = {"t0-gamma": "gamma", "Chronos-2": "chronos"}[r.model]
        M = sims["joint"]["EQUAL6"]
        gain = 100 * (1 - series(M, "C", model, r.input) / series(M, "A", model, r.input))
        vals = stats(gain)[:3]
        np.testing.assert_allclose(vals, [r.estimate, r.low, r.high], atol=0.005001, rtol=0)
assert seen == len(reference) == 1152
r = pd.read_csv(root / "inputs/replay.csv", float_precision="round_trip")
assert set(r.case) == selected and len(selected) == 54
assert r.groupby(["case", "config", "model", "arm"]).size().eq(3).all()
assert len(r) == 2460 and r.groupby("mode").size().eq(820).all()
assert (r.loc[r["mode"].isin(["original", "reverse"]), "max_abs"] == 0).all()
assert r.pass_current.all() and (~r.pass_old).sum() == 43
same(r.filter(regex=r"^d[1-6]$").abs().max(axis=1), r.max_abs)
