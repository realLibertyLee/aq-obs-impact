"""Six-hour controlled task. Axes start on 2021-01-01 at 00 UTC."""

import hashlib
import heapq
import itertools
from pathlib import Path

import numpy as np
import pandas as pd


def masks():
    items = pd.read_csv(Path(__file__).with_name("masks.csv"), encoding="utf-8-sig")
    return {
        r.input_id: np.array(
            [list(r.target_mask_t23_to_t[1:]), list(r.source_mask_t23_to_t[1:])]
        )
        == "1"
        for r in items.itertuples()
    }


MASKS = masks()
arms = ("F0", "FS", "O0", "OS", "FT", "OT")


def cases(records, neighbors):
    """Pair complete six-hour cases with their nearest station and split repeated mass."""
    d = records.loc[
        (records.group == "all_strata")
        & (records.horizon_h == 6)
        & (records.H == 24)
        & (records.valid_h1 == 24)
    ].copy()
    k = ["variant", "pollutant", "topology_id", "series_id", "physical_site_id"]
    nb = neighbors.loc[
        neighbors.input_rank == 1, k + ["neighbor_series_id", "neighbor_site_id"]
    ]
    x = d.merge(nb, on=k, how="left", validate="m:1")
    assert x.neighbor_series_id.notna().all() and x.origin_index.ge(35064).all()
    assert x.target_index.eq(x.origin_index + 6).all() and x.target_index.lt(43824).all()
    keys = ["variant", "pollutant", "physical_site_id", "origin_index"]
    x = x.drop_duplicates(keys + ["series_id", "neighbor_series_id"]).copy()
    x["mass"] = 1 / x.groupby(keys).series_id.transform("size")
    return x


def histories(axes, cases):
    x = np.array(
        [
            [axes[s][t - 167 : t + 1] for s in pair]
            for pair, t in zip(
                zip(cases.series_id, cases.neighbor_series_id), cases.origin_index
            )
        ]
    )
    y = np.array([axes[s][t + 6] for s, t in zip(cases.series_id, cases.origin_index)])
    assert np.isfinite(x[:, :, -24:]).all() and np.isfinite(y).all()
    return x, y


def visible(x, w, a):
    """Keep earlier local readings only for the retained week."""
    x = x[:, :, -w:].copy()
    x[:, 1, :-24] = np.nan
    x[:, :, -24:][:, ~MASKS[a]] = np.nan
    assert np.array_equal(
        np.isfinite(x[:, :, -24:]), np.broadcast_to(MASKS[a], (len(x), 2, 24))
    )
    return x


def control(raw, arm):
    x = visible(raw, 168, arm)
    x[:, :, :144] = np.nan
    return x


def features(x, mus, w, arm):
    mu, sd = mus
    b = visible(x, w, arm)
    mask = np.isfinite(b)
    z = np.where(mask, (b - mu[:, :, None]) / sd[:, :, None], 0.0)
    return np.concatenate([z, mask], axis=1).reshape(len(x), -1)


def pack(raw, config, arm):
    if config == "B":
        return control(raw, arm)
    return visible(raw, {"A": 24, "C": 168}[config], arm)


def persistence(x):
    valid = np.isfinite(x[:, 0])
    assert valid.any(axis=1).all()
    return x[np.arange(len(x)), 0, -1 - valid[:, ::-1].argmax(axis=1)]


def normalize_pairs(axes, pairs):
    stats = {}
    for s in set(itertools.chain.from_iterable(pairs)):
        a = axes[s][:26280].astype(float)
        stats[s] = np.nanmean(a), np.nanstd(a)
    mu, sd = np.array([[stats[t], stats[s]] for t, s in pairs]).transpose(2, 0, 1)
    assert (sd > 1e-10).all()
    return mu, sd


def fit_shared(model, axes, training, w):
    # One rotation list per collection, pollutant and width. Fit across six arms.
    assert len(training) == 12000 and training.t.min() >= w - 1 and training.t.max() + 6 < 26280
    pairs = list(zip(training.target, training.donor))
    stats = normalize_pairs(axes, pairs)
    x = np.array(
        [[axes[s][i - w + 1 : i + 1] for s in pair] for pair, i in zip(pairs, training.t)]
    )
    y = np.array([axes[s][i + 6] for s, i in zip(training.target, training.t)], float)
    X = np.concatenate([features(x, stats, w, arm) for arm in arms])
    z = np.tile((y - stats[0][:, 0]) / stats[1][:, 0], 6)
    if model == "Ridge":
        from sklearn.linear_model import Ridge

        reg = Ridge(alpha=20.0, fit_intercept=True, solver="cholesky")
    elif model == "CatBoost":
        from catboost import CatBoostRegressor

        reg = CatBoostRegressor(
            task_type="CPU",
            thread_count=3,
            loss_function="RMSE",
            iterations=160,
            depth=5,
            learning_rate=0.08,
            l2_leaf_reg=3,
            random_seed=2718,
            verbose=False,
            allow_writing_files=False,
        )
    else:
        raise KeyError(model)
    return reg.fit(X, z)


def predict_shared(reg, x, stats, w, arm):
    return reg.predict(features(x, stats, w, arm)) * stats[1][:, 0] + stats[0][:, 0]


# nn is the first-neighbor table. Restrict each axis in a to the training years.
def training_roster(cell, nn, a):
    """Rotate across station pairs, preserving the original hash order within each pair."""
    a = {s: x[:26280] for s, x in a.items()}
    nn = nn[nn.input_rank == 1]
    v, p = cell
    d = nn[(nn.variant == v) & (nn.pollutant == p)]
    ordered = sorted(set(zip(d.series_id, d.neighbor_series_id)))
    q = {24: [], 168: []}
    ro = []
    for t, s in ordered:

        def valid(k):
            z = np.r_[0, np.isfinite(a[k]).cumsum()]
            return z[24:] - z[:-24] == 24

        eligible = np.flatnonzero((valid(t) & valid(s))[:-6] & np.isfinite(a[t][29:])) + 23
        key = f"2718|{t}|{s}|".encode()
        hashes = [
            (hashlib.sha256(key + str(i).encode()).digest(), i) for i in eligible.tolist()
        ]
        hashes.sort()
        for w in [24, 168]:
            z = [i for _, i in hashes if i >= w - 1]
            q[w].append([(j, t, s, k) for j, k in enumerate(z[:12000])])
    for w in [24, 168]:
        for j, t, s, i in itertools.islice(heapq.merge(*q[w]), 12000):
            ro.append((v, p, w, j, t, s, i))

    columns = ["variant", "pollutant", "w", "rotation", "target", "donor", "t"]
    return pd.DataFrame(ro, columns=columns)
