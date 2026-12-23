"""US station-cluster calculations. Inputs carry additive error totals, never forecast values."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

base = Path(__file__).resolve().parents[1] / "inputs"
spec = json.loads((base / "america.json").read_text())
z = dict(np.load(base / "america.npz", allow_pickle=False))
G = spec["groups"]
M = spec["models"]
groups = G + ["BB_sparse_equal3"]


def write(rows, cols, name):
    pd.DataFrame(rows, columns=cols.split()).to_csv(name + ".csv", index=False)


def weights(rng, n):
    """Resample stations, retaining all forecasts from a sampled station."""
    return rng.multinomial(n, np.full(n, 1 / n), size=2000)


def interval(a):
    v = a[np.isfinite(a)]
    return [*np.quantile(v, [0.025, 0.975]), len(v)]


req = pd.DataFrame(z["requests"], columns="g setting site query channels aux nei above".split())
layout = pd.DataFrame(z["layout"], columns="g setting site n".split())
assert np.array_equal(
    req.groupby(["g", "setting", "site"]).size().reset_index().values, layout.values
)
req["group"] = req.g.map(dict(enumerate(G)))
req["setting_id"] = req.setting.map(dict(enumerate(spec["settings"])))
req["matched"] = 24 * req.channels
req["zero"] = req.channels == 0
req["a"] = req.aux > 0
req["b"] = req.nei > 0
req["ab"] = req.a & req.b
c = req.groupby(["setting_id", "group"]).agg(
    occurrences=("site", "size"),
    matched_slots=("matched", "sum"),
    aux_slots=("aux", "sum"),
    neighbor_slots=("nei", "sum"),
    no_match=("zero", "sum"),
    any_aux=("a", "sum"),
    any_neighbor=("b", "sum"),
    both=("ab", "sum"),
)
c.to_csv("EPA_coverage.csv")
assert len(c) == 540
sd = z["scale"]
assert (sd > 0).all()
# Preserve the stream position of the preceding persistence calculations.
stream = np.random.default_rng(20261031)
for n in spec["advance"]:
    weights(stream, n)
# The balanced analysis pools the low, medium and high strata with equal weights.
blocks = []
for gi, g in enumerate(groups):
    jj = [gi] if gi < 6 else [3, 4, 5]
    u = layout[layout.g.isin(jj)]
    rows = req[req.g.isin(jj)]
    frame = pd.Index(sorted(set(u.site)) if gi < 6 else u.site.unique())
    k = u.setting.to_numpy() + 90 * (u.g.to_numpy() - jj[0])
    count = 90 * len(jj)
    s = frame.get_indexer(u.site)
    assert len(np.unique(k)) == count
    scales = np.zeros(count)
    scales[k] = sd[u.index]
    assert np.array_equal(scales[k], sd[u.index])
    blocks.append(
        (
            u,
            s,
            k,
            frame,
            scales,
            [len(rows), rows["query"].nunique(), len(frame), rows.setting.nunique()],
        )
    )
joint = []
levels = {}
paired = {}
for mi, m in enumerate(M):
    for gi, (u, s, k, frame, scales, counts) in enumerate(blocks):
        n = len(frame)
        w = weights(stream if gi < 6 else np.random.default_rng(20261102), n).astype(float)
        e = z["abs_sum"][u.index, 2 * mi : 2 * mi + 2]
        ss = z["sq_sum"][u.index, 2 * mi : 2 * mi + 2]
        b = np.zeros((n, len(scales), 5))
        b[s, k] = np.column_stack((u.n, e, ss))
        den, L, R, L2, R2 = b.sum(0).T
        a = (L - R) / (den * scales)
        point = [
            a.mean(),
            ((np.sqrt(L2 / den) - np.sqrt(R2 / den)) / scales).mean(),
            (100 * (L - R) / L).mean(),
        ]
        mass = np.bincount(s, weights=u.n / den[k])
        gain = np.bincount(s, weights=(e[:, 0] - e[:, 1]) / (scales[k] * den[k]))
        if gi in [0, 1]:
            levels[m, gi] = [(x / (den * scales)).mean() for x in [L, R]]
        if gi in [1, 2, 3, 4]:
            paired[m, gi] = (frame, mass, gain, a.reshape(18, 5).mean(1))
        N, reference_abs, joint_abs, reference_sq, joint_sq = (
            (w @ b.reshape(n, -1)).reshape(2000, len(scales), 5).transpose(2, 0, 1)
        )
        with np.errstate(invalid="ignore", divide="ignore"):
            reps = [
                (w @ gain) / (w @ mass),
                ((np.sqrt(reference_sq / N) - np.sqrt(joint_sq / N)) / scales).mean(1),
                (100 * (reference_abs - joint_abs) / reference_abs).mean(1),
            ]
        for j, metric in enumerate(
            ["normalized_MAE_gain", "normalized_RMSE_gain", "relative_MAE_pct"]
        ):
            joint.append(
                [
                    "R1",
                    m,
                    groups[gi],
                    metric,
                    "reference minus joint; % within setting for relative MAE",
                    point[j],
                    *interval(reps[j]),
                    *counts,
                ]
            )
write(
    joint,
    "study model group metric comparison point low high valid_draws n uniq sites settings",
    "EPA_joint",
)
# Use pollutant-specific thresholds and station draws for the upper tail.
high = []
for pi, (p, f) in enumerate(sorted(spec["tail"].items())):
    frame = pd.Index(f["frame"])
    w = weights(np.random.default_rng(f["entropy"]), len(frame))
    for g, pop in [(1, "Zero"), (0, "Natural")]:
        ii = np.where((z["tail"][:, 0] == pi) & (z["tail"][:, 1] == g))[0]
        s, n = z["tail"][ii, 2:].T
        wt = np.vstack([np.ones(len(s)), w[:, frame.get_indexer(s)]])
        assert frame.get_indexer(s).min() >= 0
        mask = req.setting_id.str.startswith("AQS_" + p + "_") & (req.above == 1) & (req.g == g)
        rows = req.loc[mask]
        assert rows.groupby("site").size().to_dict() == dict(zip(s, n))
        with np.errstate(invalid="ignore"):
            losses = (wt @ z["tail_sum"][ii]) / (wt @ n)[:, None]
        for m, d in zip(M, (losses[:, ::2] - losses[:, 1::2]).T):
            lo, hi, num = interval(d[1:])
            high.append(
                [
                    p,
                    "target_P95",
                    pop,
                    m,
                    "MAE",
                    f["unit"],
                    f["threshold"],
                    d[0],
                    lo,
                    hi,
                    len(rows),
                    rows["query"].nunique(),
                    len(s),
                    len(set(rows.setting // 5)),
                    len(set(rows.setting % 5)),
                    num,
                ]
            )
write(
    high,
    "pollutant condition population model metric unit threshold point low high n unique sites tasks seeds valid_draws",
    "EPA_high",
)
# Adjacent support levels share the same draw on their union of stations.
display = []
order = ["CatBoost", "TabPFN", "TabICL", "DLinear", "ModernTCN", "iTransformer", "GRU-D"]
def rounded(arr, d=5):
    return [round(float(x), d) for x in arr]


for left, right, label in [
    (1, 2, "near_zero_minus_zero"),
    (3, 4, "medium_minus_low"),
]:
    stations = pd.Index(sorted(set(blocks[left][3]) | set(blocks[right][3])))
    draw = weights(np.random.default_rng([20261108, 0]), len(stations))
    for m in order:
        values = []
        for gi in [left, right]:
            frame, mass, gain, tasks = paired[m, gi]
            wt = np.vstack([np.ones(len(frame)), draw[:, stations.get_indexer(frame)]])
            values.append(((wt @ gain) / (wt @ mass), tasks))
        d = values[1][0] - values[0][0]
        display.append(
            [
                m,
                label,
                "R1",
                "paired_gain",
                "normalized_mae",
                *rounded([d[0], *interval(d[1:])[:2]], 4),
                int((values[1][1] < values[0][1]).sum()),
            ]
        )
wt = weights(np.random.default_rng(20261102), spec["frame"])
effects = {}
for (g, s), v in layout[layout.g < 2].groupby(["g", "setting"]):
    for condition in [False, True]:
        u = v[z["within"][v.index]] if condition else v
        w = np.vstack([np.ones(len(u)), wt[:, u.site]])
        with np.errstate(invalid="ignore"):
            effects.setdefault((g, condition), []).append(
                (w @ z["fixed"][u.index]) / (w @ u.n.to_numpy())[:, None]
            )
for key, a in effects.items():
    assert len(a) == 90
    effects[key] = np.mean(a, axis=0)
for j, model in enumerate(spec["fixed"]):
    for cond, label in enumerate(["neighbor_any_distance", "neighbor_max500km"]):
        for g, sample in [(1, "zero"), (0, "natural")]:
            a = effects[g, bool(cond)][:, j]
            display.append(
                [
                    model.split("+")[0],
                    sample,
                    "fixed_width",
                    label,
                    "normalized_mae",
                    *rounded([a[0], *interval(a[1:])[:2]]),
                    None,
                ]
            )
for g, sample in [(1, "zero"), (0, "natural")]:
    for m in order:
        for label, val in zip(["reference_mae", "joint_mae"], levels[m, g]):
            display.append(
                [
                    m,
                    sample,
                    "R1",
                    label,
                    "normalized_mae",
                    round(float(val), 5),
                    None,
                    None,
                    None,
                ]
            )
write(
    display,
    "model sample protocol measure unit estimate low high tasks_smaller",
    "EPA_display_precision",
)
